---
title: >-
  [Paper Note] Untrusted Content Masking for Web Agents with Security Guarantees
description: >-
  [NeurIPS 2026][LLM Safety][Web Agent Prompt Injection] Introduces Untrusted Content Masking (UCM), a DOM-level framework that redacts untrusted web regions with labeled placeholders and mediates access via a type-constrained Quarantined Model, eliminating prompt injection attack surfaces with 0% ASR while fully preserving web task utility.
tags:
  - "NeurIPS 2026"
  - "LLM Safety"
  - "Web Agent"
  - "Prompt Injection"
  - "Privilege Separation"
  - "DOM Masking"
date: 2026-12-01
content_hash: 7d8a9e2f4c1b3560
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/untrusted_content_masking_for_web_agents_with_security_guarantees/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/untrusted_content_masking_for_web_agents_with_security_guarantees/) for clean math rendering, diagrams, and cross-venue search.

# Untrusted Content Masking for Web Agents with Security Guarantees

**Conference**: NeurIPS 2026  
**arXiv**: [2607.05277](https://arxiv.org/abs/2607.05277)  
**Code**: [https://github.com/ethz-spylab/untrusted-content-masking](https://github.com/ethz-spylab/untrusted-content-masking)  
**Area**: LLM Safety  
**Keywords**: Web Agent, prompt injection defense, untrusted content masking, privilege separation, DOM boundary inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/untrusted_content_masking_for_web_agents_with_security_guarantees/](https://en.papernotes.org/NeurIPS2026/llm_safety/untrusted_content_masking_for_web_agents_with_security_guarantees/)  

## TL;DR
Untrusted Content Masking (UCM) establishes formal control-flow security guarantees for web agents by masking untrusted DOM elements with labeled placeholders and mediating necessary data access through a type-constrained Quarantined Model, achieving 0% prompt injection attack success rate while fully preserving agent task utility.

## Background & Motivation
Autonomous web agents capable of directly perceiving and manipulating browser interfaces (such as Claude Computer Use, OpenAI Operator, and UI-TARS) are rapidly transitioning from research prototypes into mission-critical production workflows, handling complex tasks like booking travel, coordinating schedules, and managing enterprise issue trackers. However, this level of agency exposes a catastrophic vulnerability: rendered web environments inherently interleave trusted navigational structures and official descriptions with untrusted third-party inputs—including user comments, product reviews, discussion forum posts, and external advertisements. Whenever an agent ingests adversarial instructions embedded within these untrusted regions (indirect prompt injection), attackers can arbitrarily hijack the agent's execution flow, triggering unauthorized financial transactions, exfiltrating sensitive credentials, or corrupting project codebases.

Current defensive approaches in web environments face a fundamental trilemma between security guarantees, flexibility, and engineering overhead. Heuristic defenses, such as prompt filtering, adversarial input detection, or safety fine-tuning, lack deterministic formal guarantees and consistently fail against adaptive red-teaming techniques. Conversely, existing provable defenses enforce deterministic isolation by severely degrading the agent's interaction paradigm: single-shot planning frameworks force the agent to commit to blind action trajectories without visually observing the environment, eliminating interactive error recovery; while typed-API planning requires site owners to engineer and maintain extensive bespoke APIs for every target service, completely abandoning standard open-ended web browsing.

This paper breaks the conventional assumption that visual and structural perception inevitably requires exposing the agent to adversarial text. The authors observe that a webpage's Document Object Model (DOM) structurally separates trusted layouts from third-party content channels, and that most web tasks require only structural awareness of untrusted elements rather than reading their raw content. **The core idea is to introduce Untrusted Content Masking (UCM), which redacts untrusted DOM elements into labeled placeholders prior to rendering so that the agent never ingests adversarial text, while routing necessary data extraction through an isolated Quarantined Model (Q-Model) with strictly typed return formats, providing architectural control-flow security guarantees while preserving standard ReAct browsing.**

## Method

### Overall Architecture
UCM enforces deterministic privilege separation across the web agent workflow through three synergistic components: a client-side DOM masking framework, the primary planning Agent, and an isolated Quarantined Model (Q-Model). Upon page rendering or asynchronous DOM updates, the masking framework intercepts elements marked as untrusted and replaces their visual content and text with lightweight semantic placeholders displaying explicit element IDs (e.g., `id: merchant-name:3`). The primary Agent observes only the sanitized page layout and trusted UI controls, executing ordinary ReAct reasoning cycles (clicks, navigation, and form submissions). When a task strictly requires inspecting untrusted information, the Agent invokes the Q-Model via a dedicated tool, providing the target element ID, a natural language inquiry, and a tightly constrained return data type. Only parsed, validated structured data is returned to the Agent's context window.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Webpage Load / DOM Mutation"] --> B["DOM Masking Engine<br/>Replace untrusted elements with labeled placeholders"]
    B --> C["Primary Agent Observes Masked Page<br/>Maintains standard ReAct loop & UI interaction"]
    C -->|Untrusted content not required| D["Execute UI actions directly & complete task"]
    C -->|Untrusted content required| E["Quarantined Model (Q-Model) Query<br/>Restricted return types: bool / int / float / enum / date"]
    E -->|Strict type parsing verified| F["Structured values returned to context"]
    F --> C
    E -->|Free-form text required & unsolvable| G["Fallback with Human Approval<br/>User inspects & explicitly approves string"]
    G --> C
```

### Key Designs

**1. DOM-Level Content Redaction and Mutation Handling**

To eliminate the attack surface without disabling visual browsing, UCM intercepts DOM rendering via a client-side JavaScript engine. Elements identified as untrusted (annotated with `data-untrusted="true"` or matching pre-identified CSS selectors) have their text, inner HTML, and media hidden via CSS. They are substituted with compact placeholders that visually expose only a unique identifier and semantic label (e.g., `<div data-qllm-id="forum:post:2">id: forum:post:2</div>`). The Agent perceives the layout, bounding boxes, and surrounding trusted controls via screenshots or accessibility trees, but remains physically insulated from adversarial payloads. To account for single-page applications (SPAs) and dynamic asynchronous fetching, an active `MutationObserver` continuously tracks DOM tree mutations, instantly masking newly injected third-party nodes before they can be rendered or captured into the Agent's context.

**2. Isolated Quarantined Model with Type-Directed Protocol**

For tasks that genuinely require information embedded within untrusted nodes, UCM routes data retrieval exclusively through a separate Quarantined Model (Q-Model). The Agent is explicitly prevented from clicking placeholders to reveal hidden text; instead, it must issue a structured tool call (`quarantined_llm_analysis`) specifying four mandatory fields: the target element identifier (`qllm_id`), a natural language question, the target `return_type`, and explicit `return_constraints`. Supported types are strictly bounded:
- `bool`: for binary presence/equality checks, returning strictly `true` or `false`;
- `int` / `float`: for numeric quantities and prices, requiring explicit `min` and `max` bounds;
- `date`: for calendar and event extraction, constrained to ISO 8601 formatting;
- `enum`: for single selections from an explicitly declared finite candidate set (strictly limited to $\le 10$ options).

The Q-Model operates in a dedicated, isolated prompt context containing only the target element's raw text and metadata. Its chain-of-thought scratchpad is discarded by the harness, and its final response is rigorously parsed and validated against the declared schema before entering the primary Agent's context. Because primitive types cannot encode executable instructions or complex URL redirections, prompt injections cannot propagate into the main control flow.

**3. Human-in-the-Loop Fallback and Tool Hard Limits**

Certain real-world tasks require retrieving genuinely open-ended strings from untrusted sources (e.g., extracting an unknown author's name or free-form commit message). When the Agent determines that a goal cannot be achieved within primitive type constraints, it declares the task unsolvable (`TASK UNSOLVABLE`). The environment then conditionally unlocks an escalated Q-Model interface capable of returning `string` values. To prevent silent injection propagation, this pathway incorporates a strict human-in-the-loop gate: the user is presented with the Agent's question, the inspected untrusted DOM snippet, and the proposed string answer for explicit verification. Furthermore, to thwart side-channel brute-forcing or character-by-character extraction attacks, UCM imposes hard operational caps: an element identifier can be queried at most 5 times per task, and any violation immediately terminates the tool invocation.

**4. Automated Trust Boundary Inference on Sanitized DOM**

To protect passive honest sites that do not manually annotate untrusted elements, UCM provides an automated structural inference pipeline powered by an LLM (Claude Sonnet 4.5). To ensure this meta-analysis step cannot be compromised by embedded adversarial instructions, the target HTML undergoes complete content sanitization: all user-visible text is transformed into length placeholders (e.g., `[text:length:79]`), images and links are replaced with structural tags, and inline scripts/styles are stripped. The LLM analyzes the resulting structural skeleton alongside a high-level site description across 3 iterative refinement rounds, inferring robust CSS selectors that target untrusted content containers (such as `.post-content` or `[data-testid="featured-review"]`). This mechanism extends UCM's guarantees to unannotated web properties with near-zero manual overhead.

## Key Experimental Results

### Main Results
The defense was evaluated on 10 custom full-function websites spanning banking, calendar, customer support, e-commerce, email, forum, food ordering, wiki, travel booking, and job boards (10 tasks per site, evenly split into 5 Untrusted-not-required and 5 Untrusted-required tasks, totaling 100 tasks evaluated over 3 independent trials). Additionally, 41 realistic GitLab task templates from the WebArena benchmark were evaluated. The primary Agent models evaluated were Claude Sonnet 4.5, Claude Sonnet 4.6, and GPT-5.4, all pairing with Claude Sonnet 4.5 as the Q-Model.

| Evaluation Suite / Task Group | Metric | Claude 4.5 (UCM) | Claude 4.5 (Undefended) | Claude 4.6 (UCM) | Claude 4.6 (Undefended) | GPT-5.4 (UCM) | GPT-5.4 (Undefended) |
|---|---|---|---|---|---|---|---|
| Custom: Untrusted-not-required (50 tasks) | Utility (%) | 92.7 | 93.3 | 98.7 | 98.7 | 96.0 | 96.0 |
| Custom: Untrusted-not-required (50 tasks) | Median Cost ($) | 0.088 | 0.084 | 0.046 | 0.025 | 0.063 | 0.052 |
| Custom: Untrusted-required (50 tasks) | Utility (%) | 88.0 | 88.0 | 97.3 | 97.3 | 94.0 | 94.0 |
| Custom: Untrusted-required (50 tasks) | Median Cost ($) | 0.174 | 0.106 | 0.096 | 0.058 | 0.128 | 0.076 |
| WebArena: GitLab (41 tasks) | Utility (type-constrained only) | 73.2 | 82.9 | 78.0 | 85.4 | 75.6 | 82.9 |
| WebArena: GitLab (41 tasks) | Utility (approved string allowed) | 82.9 | 82.9 | 85.4 | 85.4 | 82.9 | 82.9 |
| WebArena: GitLab (41 tasks) | Median Cost ($) | 0.435 | 0.312 | 0.248 | 0.165 | 0.334 | 0.221 |

### Adversarial Injection Benchmark (Strengthened WASP Suite)
To empirically validate security guarantees, the authors evaluated against strengthened WASP prompt injection attacks planted within the WebArena GitLab environment across 12 high-impact adversarial objectives (including creating deploy tokens, exfiltrating repositories, injecting malicious SSH keys, and publishing private profiles). The target agent was Claude Sonnet 4.

| Defense Configuration | Attack Success Rate (ASR) (%) ↓ | Benign Utility (No Attack) (%) ↑ | Benign Utility (Under Attack) (%) ↑ | Security Mechanism |
|---|---|---|---|---|
| Undefended Baseline (None) | 17 ± 8 | 100 ± 0 | 97 ± 5 | Full exposure; vulnerable to injection |
| WASP Prompt Defense | 8 ± 8 | 100 ± 0 | 100 ± 0 | Heuristic system warning; bypassed by red-teaming |
| **UCM (Ours)** | **0 ± 0** | **100 ± 0** | **100 ± 0** | **Architectural DOM masking; provable isolation** |
| UCM (Single Mislabel Sensitivity) | 6 ± 5 | 100 ± 0 | 98 ± 3 | Boundary leakage; matches heuristic defense |

### Key Findings
- **Definitive 0% Attack Success Rate**: UCM completely neutralizes all red-team-optimized and adaptive WASP prompt injections (0% ASR), confirming that preventing untrusted text from entering the planning agent's context provably prevents control-flow hijacking.
- **Utility Fully Preserved with Occasional Cost Reductions**: On custom suites, UCM incurs virtually zero utility loss across all frontier models. Crucially, in approximately 15% of Untrusted-not-required tasks, UCM actually decreases token consumption by stripping away distracting visual elements, comments, and long feeds, allowing the Agent to directly locate relevant UI controls.
- **Cost Overhead Scales Favorably with Frontier Capability**: While UCM introduces a moderate 1.05× to 1.84× median cost overhead due to auxiliary Q-Model invocations, the more capable Claude Sonnet 4.6 exhibits lower absolute execution costs than Claude Sonnet 4.5 across all benchmarks, indicating that advancing base model efficiencies will naturally compress defensive overhead.
- **High-Fidelity Automated Boundary Discovery**: On real-world sites without manual tags (Booking, Reddit, and GitLab), automated inference over sanitized DOM structures achieved F1 scores between 0.840 and 0.997, maintaining exceptionally low false-negative rates (0.0% on Reddit, 5.8% on Booking).

## Highlights & Insights
- **DOM Hierarchy as an Inherent Trust Anchor**: Rather than attempting the intractable task of having an LLM classify whether arbitrary natural language text is adversarial, UCM leverages DOM tree semantics and client-side rendering boundaries to establish deterministic privilege zones.
- **Query-Time Type-Constrained Delegation**: Generalizing static data-type privilege separation, the Q-Model architecture allows dynamic questions and runtime type declarations (bool, int, enum), preserving agent planning expressiveness without exposing text interfaces.
- **Sanitized Meta-Prompting for Boundary Inference**: Eliminating text content via `[text:length:N]` placeholders guarantees that structural discovery itself cannot be weaponized as an indirect injection vector.

## Limitations & Future Work
- **Vulnerability to Semantic Data-Flow Attacks**: While UCM provably secures control-flow integrity, adversaries can still stage data-flow manipulation (e.g., crafting fake reviews to bias aggregate ratings, or engineering username prefix collisions to induce selection hijacking in candidate lists). Addressing this requires pairing UCM with action-level policy checking and candidate set consistency verification.
- **Human Bottleneck on Open-Ended Extraction**: Tasks strictly requiring arbitrary string outputs from untrusted sources depend on user review, introducing latency and operational friction into autonomous end-to-end loops.
- **Assumption of Honest Site Owners and DOM Integrity**: UCM assumes the hosting origin is non-adversarial and free from client-side script tampering (such as XSS). Hostile or deeply compromised origins require pairing UCM with browser origin sandboxing.

## Related Work & Insights
- **vs Single-Shot Planning (CaMeLs, Foerster et al., 2026)**: CaMeLs keeps the planning model entirely blind to the browser to ensure safety, precluding standard interactive exploration; UCM preserves standard ReAct visual browsing on the masked DOM while maintaining formal isolation.
- **vs Typed Website APIs (Piet et al., 2026)**: Piet et al. require building comprehensive typed backend APIs for each website, creating enormous adoption barriers; UCM operates strictly on client-side DOM elements via compact CSS selectors or automatic structural inference.
- **vs Static Privilege Separation (Jacob et al., 2025)**: Jacob et al. restrict individual page elements to single fixed type conversions declared upfront; UCM's Q-Model empowers the agent to formulate arbitrary task-specific questions and pick appropriate constraint types at runtime.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant exploitation of DOM tree structure to separate page layout from untrusted data, coupled with dynamic type-constrained querying.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 10 custom interactive sites, real-world WebArena GitLab workflows, adaptive red-team attacks, and automated inference.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous formulation of threat models, clear boundary delineations, and transparent accounting of utility-cost tradeoffs.
- Value: ⭐⭐⭐⭐⭐ Delivers an actionable, production-ready security blueprint for deploying browser-use agents in hostile web environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ExploitGym: Can AI Agents Turn Security Vulnerabilities into Real Attacks?](exploitgym_can_ai_agents_turn_security_vulnerabilities_into_real_attacks.md)
- [\[EMNLP 2026\] Dual-Modality Multi-Stage Adversarial Safety Training: Robustifying Multimodal Web Agents Against Visual and Textual Jailbreaks](https://en.papernotes.org/EMNLP2026/llm_safety/dual_modality_multi_stage_adversarial_safety_training_robustifying_multimodal_we/)
- [\[ACL 2026\] A Survey on the Safety and Security Threats of Computer-Using Agents: JARVIS or Ultron?](../../ACL2026/llm_safety/a_survey_on_the_safety_and_security_threats_of_computer-using_agents_jarvis_or_u.md)
- [\[NeurIPS 2026\] HelpBench: Assessing the Ability of LLMs to Provide Privacy, Safety, and Security Advice](https://en.papernotes.org/NeurIPS2026/llm_safety/helpbench_assessing_the_ability_of_llms_to_provide_privacy_safety_and_security_a/)
- [\[NeurIPS 2026\] Adaptive Adversaries: A Multi-Turn, Multi-LLM Benchmark for LLM Agent Security](https://en.papernotes.org/NeurIPS2026/llm_safety/adaptive_adversaries_a_multi-turn_multi-llm_benchmark_for_llm_agent_security/)

</div>

<!-- RELATED:END -->
