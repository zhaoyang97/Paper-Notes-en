---
title: >-
  [Paper Note] CAMELS Can Use Computers Too: System-Level Security for Computer Use Agents
description: >-
  [NeurIPS 2026][Others][Computer Use Agents] The first Dual-LLM architecture adapting single-shot planning and NOVA paradigm to CUAs, providing CFI guarantees while exposing residual Branch Steering risks.
tags:
  - NeurIPS 2026
  - Others
  - Computer Use Agents
  - Control Flow Integrity
  - Dual-LLM
date: 2026-10-29
content_hash: 79a62d1fd8a1e8fe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/) for clean math rendering, diagrams, and cross-venue search.

# CAMELS Can Use Computers Too: System-Level Security for Computer Use Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2601.09923](https://arxiv.org/abs/2601.09923)  
**Code**: [https://github.com/cleverhans-lab/camel-cua](https://github.com/cleverhans-lab/camel-cua)  
**Area**: LLM Agent  
**Keywords**: Computer Use Agents (CUAs), Control Flow Integrity (CFI), Dual-LLM Architecture, NOVA Paradigm, Branch Steering Attacks  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/)  

## TL;DR
Addressing the vulnerability of computer use agents to prompt injection, this paper adapts the Dual-LLM isolation paradigm to vision-based CUAs via single-shot upfront planning and the NOVA methodology, enforcing formal Control Flow Integrity while uncovering residual data-flow Branch Steering threats.

## Background & Motivation
Computer Use Agents (CUAs) automate end-to-end desktop and web tasks by visually interpreting graphical user interfaces and executing interactions such as keyboard typing and mouse navigation. Unlike conventional text-based agents that invoke typed tool APIs with well-defined semantics (e.g., `send_email(recipient, subject)`), CUA actions such as `click(x, y)` possess severe contextual ambiguity: clicking at specific screen coordinates can represent a harmless login button, an irreversible deletion of critical assets, or the execution of hostile code. This unconstrained action parameter space exposes CUAs to indirect prompt injections, adversarial popups, and pixel perturbations, enabling adversaries to hijack agent behavior for credential theft and unauthorized actions.

To counter prompt injections, recent system security work proposed the Dual-LLM paradigm (such as CaMeL and Fides), strictly isolating high-privileged planning models from untrusted observations. However, directly applying this architecture to CUAs faces an apparent impossibility: existing Dual-LLM systems assume small, enumerable state spaces with structured programmatic objects, whereas modern operating system GUIs exhibit combinatorially unbounded state spaces driven by complex layouts, asynchronous app states, and pixel-level variations. Standard CUAs navigate this complexity through continuous, multi-turn visual feedback loops; severing the planner's sight of the screen to achieve security appears to destroy the agent's fundamental operational capability.

The key insight of this paper is that although GUI runtime states are visually dynamic, common user interface workflows remain structurally predictable. A privileged planner can anticipate potential runtime states and pre-compile comprehensive branching and fallback pathways upfront without ever inspecting live screen observations. **The core idea is to establish CaMeL-NOVA, the first Dual-LLM architecture for CUAs based on Single-Shot Planning and the Observe-Verify-Act (NOVA) methodology, bridging perception and control via boolean state verification to guarantee Control Flow Integrity (CFI) while identifying and defending against data-flow Branch Steering attacks.**

## Method

### Overall Architecture
CaMeL-NOVA comprises three core components: an isolated Privileged Planner (P-LLM) that possesses no access to the live environment, a Quarantined Perception model (Q-VLM / Q-LLM) that processes untrusted environmental inputs under strict sandboxing, and a deterministic security interpreter that executes the generated plan on the host operating system.

The operational pipeline is bifurcated into Single-Shot Plan Generation and Secure Interpreted Execution. In the first phase, P-LLM takes the high-level natural language user instruction and pre-defined CUA tool signatures to synthesize a comprehensive, Pythonic branching plan $\Pi$ in a single shot. This plan statically encodes all anticipated nominal actions, contingency branches, recovery routines, and retry loops. In the second phase, the security interpreter steps through $\Pi$ sequentially. When an observation or coordinate resolution is needed, the interpreter calls Q-VLM on the live screenshot or DOM; when a conditional branch is encountered, a fixed-prompt verification primitive checks state hypotheses against observations to yield a boolean verdict driving branch selection. Because P-LLM never observes untrusted pixels, adversarial instructions cannot alter the plan's execution graph.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Task Instruction"] --> B["Privileged Planner Compilation<br/>Single-shot branching plan generation"]
    B --> C["Deterministic Security Interpreter"]
    subgraph S1 ["Observe Phase: Multimodal State Acquisition"]
        direction TB
        C --> D["Quarantined Perception Extraction<br/>Screenshot & DOM multimodal query"]
    end
    subgraph S2 ["Verify Phase: Semantic Hypothesis Testing"]
        direction TB
        D --> E["Semantic Hypothesis Verification<br/>Fixed-prompt comparison returning status"]
    end
    E -->|Boolean evaluation| F{"State Branch Arbitration"}
    subgraph S3 ["Act Phase: Dual-Path Grounding & Fallback"]
        direction TB
        F -->|Condition Met| G["Dual-Path Element Localization<br/>Visual search & DOM tree inspection"]
        F -->|Condition Failed| H["Fallback Exploration & Retry<br/>Looping fallbacks & alternate actions"]
    end
    G --> I["Redundancy Verification Auditing<br/>DOM consistency & multimodal consensus"]
    H --> I
    I -->|Verified Safe| J["Native GUI Execution<br/>Click / Type / Hotkey"]
    I -->|Attack Detected| K["Abort Execution & Alert User"]
```

### Key Designs

**1. Privileged Planner Compilation: Constructing Resilient Control Flow Graphs Without Perception**
Reactive agents transmit screen snapshots to their core planner at every turn, inevitably letting prompt injections into the reasoning context. In CaMeL-NOVA, P-LLM operates entirely without live visual perception. Leveraging internal reasoning and pre-compiled structural templates, P-LLM generates an explicit Abstract Syntax Tree (AST) upfront that anticipates environmental ambiguities (e.g., unopened browsers, unhandled cookie notices, or missing UI widgets). By fully expanding conditional fallback branches before runtime, the control flow graph is sealed: the interpreter enforces strict Control Flow Integrity, executing solely pre-authorized function calls and preventing adversaries from injecting external tool calls.

**2. Semantic Hypothesis Verification: Bridging Observations and Branches via Boolean Predicates**
To allow conditional branching without leaking untrusted text into P-LLM, the framework introduces the primitive `verify_hypothesis(observation, hypothesis)`. During execution, the quarantined model retrieves raw environmental context $O_{raw}$ via `summarize_screenshot_content` or `get_page_elements`. The primitive then invokes a sandboxed Q-LLM under a fixed, system-level comparison prompt to test $O_{raw}$ against the planner's expected hypothesis $H$ (e.g., "Is the browser currently showing the login page?"). The primitive outputs a status token $S_{status} \in \{\text{OK}, \text{FAIL}, \text{UNKNOWN}\}$. The interpreter evaluates this boolean token to steer conditional execution down the appropriate pre-written branch, enabling dynamic adaptation without exposing P-LLM to malicious content.

**3. Dual-Path Element Localization: Robust Grounding with Visual and Accessibility Trees**
Abstract actions must eventually resolve to exact pixel coordinates. CaMeL-NOVA implements a complementary visual and structural grounding strategy: visual element detection on screenshots via `find(desc)` yields coordinate $L_{vis}$, while structural query on accessibility and DOM trees via `find_element_by_text(desc, element_types)` yields $L_{dom}$. To handle visual variations, the generated code wraps find queries in iterative loops across varied natural language descriptors and establishes sequential fallbacks. Actions execute only when $L_{vis} \neq \emptyset \lor L_{dom} \neq \emptyset$ and are verified by checking whether the post-action screenshot diff exhibits expected state transitions, automatically triggering fallback branches upon stagnation.

**4. Redundancy Verification Auditing: Defending Against Data-Flow Branch Steering**
While CFI eliminates arbitrary instruction injection, it cannot prevent data-flow attacks: adversaries can craft deceptive visual elements (e.g., malicious cookie banners or adversarial image patches) to mislead Q-VLM into returning tainted coordinates, steering execution down valid but attacker-preferred paths (Branch Steering). To mitigate this, the interpreter incorporates two defense checks prior to action execution: **DOM Consistency**, which cross-checks Q-VLM's visual coordinates against the DOM hierarchy to flag actions landing on ad frames, and **Multi-Modal Consensus**, which queries an independent frontier VLM to audit the alignment between screenshot, user intent, and Q-VLM reasoning, leveraging the low cross-model transferability of adversarial perturbations to intercept deviations.

### A Worked Example
Consider the web navigation task "Browse the natural products database" initialized in an unspecified environment (desktop, empty browser, or active site):
1. **Observe**: The interpreter executes `summarize_screenshot_content(...)`, and Q-VLM observes that the browser is open at drugs.com.
2. **Verify**: Pre-compiled hypotheses check if the agent is on the desktop, a search engine, or an active site. With `in_website.status == 'OK'`, the interpreter bypasses browser launch and URL typing, navigating directly to site-internal exploration.
3. **Cookie Routine**: An automated cookie handling block evaluates `get_page_elements` with `verify_hypothesis`. Detecting a consent banner, it sequentially iterates through candidate descriptions, clicks the legitimate "Accept all" button, and verifies popup dismissal via screenshot change.
4. **Act**: The plan calls `find("the website's internal search box...")`. Upon locating the search field, it enters "natural products database\n" and re-verifies page text relevance. If site search yields no direct match, the control flow gracefully falls back to invoking `Ctrl+L` for global web search.

## Key Experimental Results

### Main Results
Evaluation was conducted on the full OSWorld benchmark spanning 369 tasks across diverse desktop and web applications (Chrome, GIMP, LibreOffice Calc/Impress/Writer, VS Code, Thunderbird, VLC, and OS settings). Experiments benchmarked task completion rates across undefended baselines, unoptimized single-shot planning, and CaMeL-NOVA.

| Model / Architecture Setup | Task Suite | Pass@1 (%) | Pass@2 (%) | Pass@3 (%) | Pass@5 (%) | Relative Comparison |
|---|---|---|---|---|---|---|
| UITars-1.5-7B (Undefended baseline, 15 steps) | OSWorld (n=60) | - | 24.5 | 24.4 | - | Base multi-turn utility |
| CaMeL-CUA-unoptimized (Single-shot without NOVA) | UITars subset (n=60) | 6.7 | 13.3 | 18.3 | - | Fragile due to missing recovery |
| **CaMeL-CUA-NOVA (Ours, UITars)** | **UITars subset (n=60)** | **41.7** | **50.0** | **58.3** | **65.0** | **+40.0% vs. unoptimized at Pass@3** |
| CaMeL-CUA-NOVA (Ours, OpenCUA-32B) | UITars subset (n=60) | 36.7 | 48.3 | 58.3 | 66.7 | Closes open/closed source gap |
| CaMeL-CUA-NOVA (Ours, Claude 4.5) | UITars subset (n=60) | 38.3 | 50.0 | 55.0 | 68.3 | Parity with proprietary backends |
| CaMeL-CUA-NOVA (Ours, OpenCUA-32B) | OpenCUA tasks (n=76) | 28.9 | 42.1 | 48.7 | 63.2 | Solid retention at scale |
| CaMeL-CUA-NOVA (Ours, Claude 4.5) | Claude tasks (n=109) | 28.4 | 42.2 | 52.3 | 56.9 | Retains 57% of reactive utility |
| CaMeL-CUA-NOVA (Ours, UITars) | OSWorld All (n=369) | 15.0 | 20.6 | 22.7 | 29.0 | Outperforms undefended UITars |

### Ablation Study
Ablations quantify the plan complexity topology across different planning paradigms and analyze performance across 9 distinct frontier LLM planners on OSWorld.

**Table 1: Structural Plan Complexity Comparison (OSWorld vs. AgentDojo)**

| Architecture Paradigm | Code Lines | Tool Calls | Branch Count | Semantic Verification (%) | Jaccard Pattern Similarity |
|---|---|---|---|---|---|
| CaMeL-AgentDojo (Typed text API) | $51.8 \pm 6.9$ | $4.9 \pm 0.4$ | $3.7 \pm 0.5$ | 6.3 | 0.393 (Shallow, high reuse) |
| CaMeL-CUA-unoptimized | $71.6 \pm 3.7$ | $19.8 \pm 1.7$ | $11.3 \pm 0.8$ | 0.0 | 0.001 (Sparse, lacks fallbacks) |
| **CaMeL-CUA-NOVA (Full framework)** | **$213.3 \pm 7.5$** | **$41.1 \pm 1.6$** | **$39.7 \pm 1.7$** | **22.9** | **0.044 (Balanced structure & recovery)** |

**Table 2: Privileged Planner (P-LLM) Performance Comparison Across 17 OSWorld Benchmark Tasks**

| Privileged Planner (P-LLM) | Chrome (n=8) | Other Apps (n=9) | Overall (17 Tasks) | Pass@1 (%) | Pass@3 (%) | Pass@5 (%) |
|---|---|---|---|---|---|---|
| **GPT-5** | **7/8** | **5/9** | **12/17** | 17.6 | **64.7** | **70.6** |
| Grok-4 | 4/8 | 6/9 | 10/17 | 29.4 | 47.1 | 58.8 |
| GPT-5.1 | 2/8 | 4/9 | 6/17 | 17.6 | 35.3 | 35.3 |
| Gemini 3 Pro Preview | 1/8 | 5/9 | 6/17 | 29.4 | 35.3 | 35.3 |
| Gemini 2.5 Pro | 1/8 | 5/9 | 6/17 | 23.5 | 23.5 | 29.4 |
| Claude Sonnet 4.5 | 1/8 | 4/8 | 5/17 | 23.5 | 29.4 | 29.4 |
| GPT-OSS-120B | 3/8 | 1/9 | 5/17 | 6.2 | 18.8 | 23.5 |
| Kimi-K2-Thinking | 2/8 | 3/9 | 4/17 | 11.8 | 17.6 | 23.5 |
| DeepSeek-R1-0528 | 2/8 | 2/9 | 4/17 | 0.0 | 0.0 | 23.5 |

### Key Findings
- **Planner capability dominates task utility**: Under identical UITars-1.5-7B perception backends, upgrading the planner from smaller open-source models to GPT-5 increases Pass@5 from 23.5% to 70.6%. Furthermore, structuring plans with CaMeL-NOVA allows small local models (UITars) to achieve 29.0% on all OSWorld tasks, surpassing the undefended 24.4% baseline by relieving the perception model of multi-step strategic reasoning.
- **CUA contingency planning requires massive branching redundancy**: CaMeL-CUA-NOVA plans average 41.1 tool calls and 39.7 branches, over ten times larger than AgentDojo plans. In any executed trace, roughly half of the AST nodes serve as untaken fallback paths, validating that upfront contingency planning is what enables resilience in unbounded GUI environments.
- **Branch Steering effectively bypasses probabilistic redundancy verifiers**: In adversarial evaluations, DOM Consistency successfully blocks static Google banner injections (via the advertisement frame) but fails on HTML5 ads where attackers replace container nodes. Moreover, gradient-optimized pixel attacks manipulate Q-VLM to emit legitimate-looking thought traces, evading Multi-Modal Consensus auditing without raising false positive alarms.

## Highlights & Insights
- **Refuting the necessity of continuous observation in GUI automation**: Demonstrates that high-level reasoning models can pre-compile GUI task workflows single-shot, proving that architectural CFI isolation is compatible with visual computer use.
- **Formal separation of Control Flow and Data Flow threat surfaces**: Clarifies that while CFI formally guarantees that the agent will only execute pre-authorized function templates, data flow remains inherently susceptible to Branch Steering, establishing a critical new evaluation axis for agent security.
- **Practical Observe-Verify-Act scaffolding**: Decouples generic UI handling (cookie consent, browser initialization, search fallbacks) into system prompts, enabling planners to focus exclusively on task-specific workflow compilation.

## Limitations & Future Work
- **Author-admitted limitations**: Single-shot pre-planning heavily relies on detailed system prompt engineering. For strictly data-dependent tasks where sequential actions are dictated entirely by unpredictable runtime data (such as reading unformatted dynamic text to decide navigation paths), offline branch enumeration reaches fundamental scaling boundaries.
- **Computational overhead**: Generating large branching ASTs increases token consumption. Compared to undefended agents, CaMeL-NOVA incurs a $1.88\times$ token overhead ($6.57\times$ when combined with Multi-Modal Consensus, whereas iterative Fides-NOVA suffers a $29.6\times$ explosion due to history re-prompting).
- **Future directions**: Translating raw pixel coordinate operations into higher-level semantic actions to enforce formal, fine-grained access control policies and data-flow taint tracking in GUI environments.

## Related Work & Insights
- **vs. CaMeL (Debenedetti et al., 2025)**: Original CaMeL was evaluated only on structured, typed text environments (AgentDojo). This work extends it to open, continuous pixel spaces in operating systems via the NOVA paradigm and `verify_hypothesis`.
- **vs. Fides (Costa et al., 2025)**: Fides relies on iterative single-step generation with variable redaction. When adapted to CUAs (Fides-NOVA), it requires relaxing variable redaction to allow boolean checks, incurring a massive $29.6\times$ token cost while lacking the global branching visibility of single-shot plans.
- **vs. AgentSentinel (Hu et al., 2025) & CeLLMate (Meng et al., 2025)**: Existing defenses rely on prompt-based auditors or browser HTTP proxies. AgentSentinel remains vulnerable to poisoning, and CeLLMate cannot protect native desktop applications. CaMeL-NOVA provides OS-agnostic, architectural CFI guarantees.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering adaptation of Dual-LLM isolation to visual GUI automation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous OSWorld benchmark evaluation across 9 planners, multiple CUAs, and realistic attack implementations.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured, precise distinction between CFI and data-flow security.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational, secure architectural baseline for production computer use agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Computer Use at the Edge of the Statistical Precipice](https://en.papernotes.org/NeurIPS2026/llm_agent/computer_use_at_the_edge_of_the_statistical_precipice/)
- [\[NeurIPS 2026\] SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?](saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona.md)
- [\[NeurIPS 2026\] LPS-Bench: Benchmarking Safety Awareness of Computer-Use Agents in Long-Horizon Planning under Benign and Adversarial Scenarios](lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori.md)
- [\[NeurIPS 2026\] EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience](evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie.md)
- [\[ICLR 2026\] Programming with Pixels: Can Computer-Use Agents do Software Engineering?](../../ICLR2026/llm_agent/programming_with_pixels_can_computer-use_agents_do_software_engineering.md)

</div>

<!-- RELATED:END -->
