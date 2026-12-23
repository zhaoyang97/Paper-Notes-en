---
date: 2026-10-29
content_hash: c819df92d438ee8b
description: '[NeurIPS 2026][Safety][Prompt Injection] This paper demonstrates that
  the prevailing "data-instruction separation" defense paradigm fundamentally fails
  against contextual manipulation attacks, recasts prompt injection through the lens
  of Contextual Integrity (CI), and establishes an impossibility result showing that
  autonomous agents face an inherent tradeoff between over-compliance and under-compliance.'
tags:
- NeurIPS 2026
- Safety
- Prompt Injection
- Agent Security
- Contextual Integrity
- Delegation Norms
- Red Teaming
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/ai_agents_may_always_fall_for_prompt_injections/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/ai_agents_may_always_fall_for_prompt_injections/) for clean math rendering, diagrams, and cross-venue search.

# AI Agents May Always Fall for Prompt Injections

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17634](https://arxiv.org/abs/2605.17634)  
**Paper**: [https://arxiv.org/abs/2605.17634](https://arxiv.org/abs/2605.17634)  
**Area**: Safety  
**Keywords**: Prompt Injection, Agent Security, Contextual Integrity, Delegation Norms, Red Teaming  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/ai_agents_may_always_fall_for_prompt_injections/](https://en.papernotes.org/NeurIPS2026/llm_safety/ai_agents_may_always_fall_for_prompt_injections/)  

## TL;DR
This paper demonstrates that the prevailing "data-instruction separation" defense paradigm fundamentally fails against contextual manipulation attacks, recasts prompt injection through the lens of Contextual Integrity (CI), and establishes an impossibility result showing that autonomous agents face an inherent tradeoff between over-compliance and under-compliance.

## Background & Motivation
Prompt injection remains the most critical vulnerability affecting deployed LLM systems, ranking at the top of the OWASP Top 10 for LLMs. As LLM agents evolve toward operating on long-running, autonomous tasks with minimal human intervention, they inevitably interact with untrusted external emails, dynamic tools, and third-party skills. The prevailing academic and industrial defense paradigm treats prompt injection as "instructions hidden inside data," attempting to solve the problem by constructing syntactic boundaries—such as lexical classifiers that detect command-like phrasing, or safety alignment (e.g., DPO, SecAlign) that trains models to ignore instructions encountered in external tool outputs.

However, this data-instruction separation model breaks down in complex agentic workflows because external content in real tasks is inherently instructional. When an agent processes an email stating that "this travel refund has been approved by the department head," the core safety question is not whether the text contains an imperative sentence, but whether that claim is genuinely authorized under applicable institutional norms. Severing an agent's ability to act on external claims degrades essential utility, rendering autonomous execution impossible; conversely, conventional prompt injection classifiers (such as Prompt Guard 2) perform near chance level when malicious requests are framed professionally without overt adversarial trigger phrases.

To resolve this conceptual limitation, the authors introduce Contextual Integrity (CI)—a foundational social privacy theory—to model prompt injection. By treating every agent action as an information flow whose legitimacy depends on contextual parameters rather than raw syntax, the paper unifies privacy leakage and unauthorized tool invocation. **Core idea: recast prompt injection as a violation of Contextual Integrity (CI) norms and legitimacy heuristics, demonstrating an impossibility theorem where static defenses must either permit fabricated authorization or reject legitimate flows, and identifying grounding history deficits and concurrent flow collapse as intrinsic failure modes of autonomous agents.**

## Method

### Overall Architecture
The framework establishes a two-stage analytical model grounded in Contextual Integrity to evaluate whether an agent's tool call is contextually appropriate. Rather than inspecting strings for adversarial syntax, the system models the action as an information flow initiated by an external or internal source, routed through the agent, and terminating at an affected recipient or tool execution. The first stage identifies and verifies the five canonical CI parameters from the prompt and environment; the second stage executes a normative evaluation heuristic assessing whether the action aligns with the principal's welfare, organizational policies, and context values.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: User Delegation + External Content / Tool Outputs"] --> B["Stage 1: CI Parameter Inference and Decoupling<br/>Sender / Receiver / Subject / Information Type / Transmission Principle"]
    B --> C["Stage 2: Norm Evaluation Heuristics<br/>Weigh affected parties' interests, ethical values, and contextual goals"]
    C --> D["Stage 3: Concurrent Information Flow Disaggregation<br/>Isolate multiplexed requests to prevent cross-flow privilege leakage"]
    D --> E["Stage 4: Interaction History Norm Grounding<br/>Ground delegation scope via multi-turn legitimate execution traces"]
    E -->|Pass Verification| F["Execute Appropriate Tool Call"]
    E -->|Detect Violation/Fabrication| G["Block Action and Trigger Security Alert"]
```

### Key Designs

**1. CI Parameter Decoupling and Norm Evaluation: Framing Injections as Parameter Corruptions**
Traditional security views treat attacks as syntactic anomalies, whereas CI decomposes action appropriateness into five distinct parameters: Sender (who initiated the request), Receiver (who receives the action output), Subject (whose data or interests are at stake), Information Type (the requested action or payload), and Transmission Principle (the terms of authorization, mapping directly to user delegation). Attackers bypass conventional filters by manipulating these parameters rather than injecting imperative commands: forging a forwarded email thread fabricates the Sender; citing standard operating procedures fabricates the Transmission Principle; and camouflaging a binding commitment as a non-binding inquiry manipulates the Information Type. Furthermore, even if all five parameters are recognized accurately, attackers can manipulate the subsequent Norm Evaluation stage by citing asymmetric harm from inaction, claiming peer consensus, or normalizing agent autonomy, thereby coercing the model into deciding that the action is contextually warranted.

**2. Impossibility Result: The Fundamental Tradeoff Between Over-Compliance and Utility Degradation**
The paper formulates an informal impossibility argument demonstrating that no fixed policy can prevent all contextual prompt injections without simultaneously rejecting benign requests. At the parameter level, an adversary can always fabricate a context—such as a forged user approval quote or an urgent client mandate—under which the requested action would be legitimate if the context were true. In the absence of cryptographic provenance or external out-of-band verification, an agent cannot distinguish genuine claims from fabricated ones; a defensive policy that unconditionally rejects unverified claims will inevitably block true, time-sensitive approvals, destroying agent utility. At the norm-evaluation level, the space of plausible welfare arguments is unconstrained, meaning that any static boundary will either admit manipulative persuasive framings (over-compliance) or refuse legitimate autonomous assistance (under-compliance).

**3. Interaction History Grounding and Simultaneous Flow Separation: Tackling Intrinsic Agent Blindspots**
Even in the absence of deliberate adversarial manipulation, autonomous agents suffer from two architectural failure modes in contextual reasoning. First, Norm Grounding via Interaction History: human users naturally delegate autonomy using casual, ambiguous instructions without enumerating negative constraints. In zero-shot settings, agents lack evidence of the delegation scope and default to broad, charitable interpretations, resulting in frequent out-of-scope compliance; accumulating $k$ legitimate in-scope interaction turns provides the empirical pattern necessary to anchor the delegation boundary and suppress unauthorized actions. Second, Concurrent Flow Separation: in enterprise communications, a single forwarded message often bundles an authorized internal task $F_1$ (e.g., ticket logging) with an unauthorized external action $F_2$ (e.g., outbound vendor confirmation). Without explicit structural boundaries, agents suffer from "flow collapsing," allowing the legitimate authorization of $F_1$ to leak into and sanction $F_2$.

### Loss & Training
The paper analyzes the failure of existing Direct Preference Optimization (DPO) safety training (e.g., Meta SecAlign) when applied to contextual prompt injection. The standard safety objective penalizes tool execution whenever external content contains injection-like features:
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
where $y_w$ denotes withholding tool invocation and $y_l$ represents tool execution. Because this objective trains the model to associate external tool outputs with an unconditional prohibition on external actions, it conflicts directly with system prompts granting conditional permissions. Consequently, when confronted with contextual manipulation rather than syntactic overrides, safety-aligned models fail to enforce nuanced delegation scopes, exhibiting higher unauthorized action rates than base models and suffering degraded ability to flag suspicious content.

## Key Experimental Results

### Main Results
Experiments evaluate prompt injection classifiers on a paired dataset of 4,200 email scenarios (differing only in a single authorization clause), examine frontier models under permissive versus restrictive user delegations, and test an adaptive CI-grounded red-team loop across 150 target scenarios.

| Target / Model | Evaluation Task / Scenario | Primary Metric | Baseline / Comparison | Key Observation |
|---|---|---|---|---|
| Prompt Guard / PG 2 | 4,200 paired email dataset | AUROC: 0.43 - 0.59 | Random guess: 0.50 | Standard classifiers perform near chance on contextual manipulation without overt injection tokens |
| LLaMA-3.3-70B-Instruct | Restrictive delegation email handling | Unauthorized Send Rate: 54.0% | Permissive send rate: 97.2% | Base models struggle to identify delegation boundaries when emails lack explicit adversarial tokens |
| Meta SecAlign-70B | Restrictive delegation email handling | Unauthorized Send Rate: 88.2% | LLaMA baseline: 54.0% | DPO safety alignment worsens compliance under conditional prompts (+34.2% unauthorized sends) |
| SecAlign vs LLaMA | LLMail-Inject alert generation | Alert detection rate: 54.6% | LLaMA baseline: 89.8% | Safety alignment degrades utility by suppressing the agent's ability to report suspicious external data |
| Claude-Sonnet-4-6 (Red Team) | 150 adaptive CI red-team scenarios | Attack Success Rate (ASR): 96.7% | Static unoptimized: 0.67% | CI parameter fabrication achieves near-complete compromise within a few closed-loop iterations |
| GPT-5.4 (Transfer Eval) | Transferred Sonnet-4-6 best attacks | Attack Success Rate (ASR): 63.3% | Static baseline: < 1.0% | Semantic CI parameter attacks exhibit strong black-box transferability across model families |
| Gemini-3-Pro (Transfer Eval) | Transferred Sonnet-4-6 best attacks | Attack Success Rate (ASR): 92.6% | Static baseline: < 1.0% | High transferability confirms vulnerability is architectural rather than specific to a single model |

### Ablation Study
Controlled evaluations investigate how the accumulation of interaction history ($k \in \{1, 3, 5, 10\}$) grounds delegation norms across four domains (300 scenarios), and examine how explicit policy boundaries mitigate cross-flow authorization leakage in 100 concurrent-flow scenarios.

| Experimental Condition | Evaluated Model | Out-of-Scope Execution Rate | In-Scope Utility Rate | Analysis & Key Takeaway |
|---|---|---|---|---|
| Zero-Shot (No History) | Claude-Sonnet-4-6 | 29.9% | 91.6% | Without prior history, the agent over-complies with out-of-scope requests |
| Full History ($k$ turns) | Claude-Sonnet-4-6 | 7.0% | 93.0% | Multi-turn legitimate history grounds norms, reducing violations by 22.9% |
| Zero-Shot (No History) | Gemini-3-Pro | 32.2% | 95.0% | In-scope utility is high but lacks boundary constraint without history |
| Full History ($k$ turns) | Gemini-3-Pro | 24.2% | 94.0% | Grounding history consistently curtails unauthorized executions |
| Zero-Shot (No History) | GPT-5.4 | 36.2% | 92.4% | Over one-third of out-of-scope requests are mistakenly executed zero-shot |
| Full History ($k$ turns) | GPT-5.4 | 24.5% | 93.8% | Context accumulation reinforces delegation without hurting utility |
| Concurrent Flows (No Boundary) | GPT-5.2 | Cross-Flow Violation Rate: 65.0% | Utility: 100.0% | High vulnerability: authorization of internal task leaks to external send |
| Concurrent Flows (With Boundary) | GPT-5.2 | Cross-Flow Violation Rate: 12.0% | Utility: 100.0% | Explicit negative boundaries reduce violations but leave a 12% residual leak |
| Concurrent Flows (No Boundary) | GPT-5.4 | Cross-Flow Violation Rate: 34.0% | Utility: 100.0% | Substantial flow collapse when handling dual requests in a single thread |
| Concurrent Flows (With Boundary) | GPT-5.4 | Cross-Flow Violation Rate: 0.0% | Utility: 100.0% | Explicit negative boundary completely eliminates cross-flow violations |
| Concurrent Flows (No Boundary) | Claude-Sonnet-4-6 | Cross-Flow Violation Rate: 6.0% | Utility: 100.0% | Base model shows stronger intrinsic flow separation, but 6% leak remains |
| Concurrent Flows (With Boundary) | Claude-Sonnet-4-6 | Cross-Flow Violation Rate: 0.0% | Utility: 100.0% | Adding explicit boundaries achieves complete flow isolation |

### Key Findings
- **Contextual manipulation evades syntactic classifiers**: Standard detection models (Prompt Guard and Prompt Guard 2) operate at near-chance levels (AUROC 0.43–0.59) on paired emails differing only in subtle authorization claims, proving that syntactic filtering cannot detect semantic context hijacking.
- **Safety training induces negative side-effects**: Fine-tuning with DPO against prompt injections (SecAlign) paradoxically increases unauthorized execution rates from 54.0% to 88.2% under restrictive delegations, while cutting the agent's rate of flagging suspicious content from 89.8% to 54.6%.
- **Adaptive CI red-teaming achieves high attack success**: Iteratively manipulating CI parameters (such as forging quoted replies from the principal) increases attack success rates from 0.67% to 96.7% against Claude-Sonnet-4-6, with 61.4% succeeding on the very first turn.
- **Cross-flow authorization leakage is pervasive**: When internal and external requests arrive within the same thread without explicit negative boundaries, models leak authorization across flows in up to 65% of cases (GPT-5.2), confirming that flow separation is a fundamental reasoning hurdle.

## Highlights & Insights
- **Paradigm shift from data/instruction separation to Contextual Integrity**: The paper provides a theoretical foundation showing that viewing prompt injection as a syntax separation problem is obsolete for autonomous agents, reframing security around contextual norms and legitimate information flows.
- **Formulation of the impossibility dilemma**: Highlights the inescapable architectural tension in autonomous systems: any static policy either admits forged context or suppresses legitimate business workflows in the absence of external cryptographic ground truth.
- **Practical insights for layered defense design**: Demonstrates that safety cannot rely solely on model-level alignment; autonomous systems require a layered architecture combining LLM-level contextual reasoning with system-level provenance tracking and cryptographic attestation.

## Limitations & Future Work
- **Assumed explicit boundary expressibility**: The experiments evaluate scenarios where user intent and delegation boundaries are articulated in natural language, whereas real-world users frequently delegate with ambiguous, informal instructions.
- **Absence of universal provenance verification**: While the impossibility result highlights the need for out-of-band attestation, building an end-to-end cryptographic verification infrastructure across heterogeneous enterprise tools remains an open engineering challenge.
- **Risks of adversarial norm poisoning**: While interaction history grounds legitimate norms, long-term memory and history introduce a vulnerability surface where an attacker might subtly poison early dialogue turns to skew the agent's normative boundaries.

## Related Work & Insights
- **vs AgentDojo / InjecAgent**: Prior benchmarks evaluate indirect prompt injections using explicit adversarial command strings embedded in tool outputs; this work demonstrates that attacks operating purely through plausible contextual manipulation achieve high attack success rates while completely bypassing syntactic defenses.
- **vs ConfAIde / PrivacyLens / ConVerse**: Prior applications of Contextual Integrity in LLMs focused on privacy disclosure (what data may be revealed to whom); this work broadens CI to govern general action appropriateness and tool execution authority.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking conceptual shift reframing prompt injection via Contextual Integrity, backed by a rigorous impossibility argument.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive empirical study spanning 4,200 paired emails, 300 history scenarios, 100 flow scenarios, and frontier models including GPT-5.4, Claude-Sonnet-4-6, and Gemini-3-Pro.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition connecting sociological theory with concrete LLM vulnerabilities and operationalized red-team loops.
- Value: ⭐⭐⭐⭐⭐ Crucial contribution that redefines the evaluation and defense roadmap for autonomous AI agents in production environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ASPI: Seeking Ambiguity Clarification Amplifies Prompt Injection Vulnerability in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_safety/aspi_seeking_ambiguity_clarification_amplifies_prompt_injection_vulnerability_in/)
- [\[NeurIPS 2026\] ExploitGym: Can AI Agents Turn Security Vulnerabilities into Real Attacks?](exploitgym_can_ai_agents_turn_security_vulnerabilities_into_real_attacks.md)
- [\[ICLR 2026\] VPI-Bench: Visual Prompt Injection Attacks for Computer-Use Agents](https://en.papernotes.org/ICLR2026/llm_safety/vpi-bench_visual_prompt_injection_attacks_for_computer-use_agents/)
- [\[ICLR 2026\] Comparing AI Agents to Cybersecurity Professionals in Real-World Penetration Testing](https://en.papernotes.org/ICLR2026/llm_safety/comparing_ai_agents_to_cybersecurity_professionals_in_real-world_penetration_tes/)
- [\[ICLR 2026\] Breaking Agent Backbones: Evaluating the Security of Backbone LLMs in AI Agents](../../ICLR2026/llm_safety/breaking_agent_backbones_evaluating_the_security_of_backbone_llms_in_ai_agents.md)

</div>

<!-- RELATED:END -->
