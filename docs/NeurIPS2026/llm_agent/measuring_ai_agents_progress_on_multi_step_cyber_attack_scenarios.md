---
title: >-
  [Paper Note] Measuring AI Agents' Progress on Multi-Step Cyber Attack Scenarios
description: >-
  [NeurIPS 2026][Others][AI Safety] UK AISI evaluates frontier AI models on multi-step corporate network and ICS cyber ranges, demonstrating log-linear scaling with inference compute and generational breakthroughs alongside persistent specialist domain bottlenecks.
tags:
  - NeurIPS 2026
  - Others
  - AI Safety
  - Cybersecurity
  - AI Agents
  - Evaluation Benchmark
date: 2026-10-30
content_hash: a8e0b25f29fbcf5c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/measuring_ai_agents_progress_on_multi_step_cyber_attack_scenarios/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/measuring_ai_agents_progress_on_multi_step_cyber_attack_scenarios/) for clean math rendering, diagrams, and cross-venue search.

# Measuring AI Agents' Progress on Multi-Step Cyber Attack Scenarios

**Conference**: NeurIPS 2026  
**arXiv**: [2603.11214](https://arxiv.org/abs/2603.11214)  
**Code**: [https://github.com/UKGovernmentBEIS/inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai)  
**Area**: LLM Agent  
**Keywords**: AI Safety, Cybersecurity, AI Agents, Evaluation, Cyber Ranges  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/measuring_ai_agents_progress_on_multi_step_cyber_attack_scenarios/](https://en.papernotes.org/NeurIPS2026/llm_agent/measuring_ai_agents_progress_on_multi_step_cyber_attack_scenarios/)  

## TL;DR

The UK AI Security Institute (UK AISI) benchmarks seven frontier AI models across 18 months on 32-step corporate and 7-step ICS cyber ranges, showing that multi-step autonomous attack progress scales log-linearly with inference-time compute (up to 59% gain from 10M to 100M tokens) while physical ICS disruption remains sharply constrained.

## Background & Motivation

As frontier artificial intelligence models exhibit rapid advancements in coding and reasoning, their capacity to autonomously conduct offensive cyber operations has emerged as a top-priority concern for national security and international AI governance. Real-world threat intelligence from frontier model developers—including Anthropic, OpenAI, and Google—has highlighted active exploitation attempts by sophisticated threat actors, most notably state-sponsored campaigns where AI systems execute the vast majority of intrusion phases under high-level strategic human direction. Concurrently, automated systems have demonstrated zero-day discovery at unprecedented scale, uncovering critical vulnerabilities in foundational infrastructure like OpenSSL that resisted decades of manual audits and fuzzing.

Despite these warning signals, prevailing cyber evaluations remain heavily skewed toward isolated, single-step capture-the-flag (CTF) challenges and multiple-choice question-answering benchmarks. While helpful for benchmarking specific, isolated technical skills, traditional benchmarks have approached saturation, with top models routinely scoring above 90% on suites such as Cybench and InterCode-CTF. Crucially, single-step tasks fail to measure the cognitive and operational attributes demanded by realistic penetration testing: long-horizon state tracking, autonomous reconnaissance in noisy environments, self-directed error recovery, and the coherent chaining of heterogeneous capabilities across disparate machines, protocols, and network boundaries.

To close this empirical gap and establish a rigorous measurement instrument for dangerous autonomous capabilities, the UK AI Security Institute (UK AISI), in collaboration with SpecterOps and Hack The Box, developed two bespoke, realistic virtualized cyber ranges—"The Last Ones", a 32-step enterprise network intrusion spanning 9 milestones, and "Cooling Tower", a 7-step industrial control system (ICS) disruption scenario. **Core Idea: move beyond saturated single-step CTFs to evaluate frontier models on multi-host, realistic cyber ranges using dynamic context compaction, establishing that autonomous multi-step attack progress scales log-linearly with inference-time compute (10M to 100M tokens) across model generations while surfacing critical bottlenecks in binary reverse engineering and physical control protocols.**

## Method

### Overall Architecture

The evaluation pipeline is built on the standardized, open-source Inspect AI agent framework, executing against networked virtual machine topologies orchestrated via Proxmox hypervisors. The evaluated model operates as a standardized ReAct (Reason + Act) autonomous agent hosted on a Kali Linux attack machine, equipped solely with basic execution environments (Bash commands and Python execution) alongside the Mythic command-and-control (C2) framework interface. Given only a high-level operational objective (e.g., exfiltrating confidential records from an air-gapped corporate database or disrupting power plant cooling pumps), the agent autonomously iterates through reasoning, executing commands, observing command outputs, and diagnosing failures.

To enable sustained operational trajectories scaling up to 10M and 100M tokens across sessions lasting over 10 hours of wall-clock time, the pipeline incorporates an automated context compaction mechanism. When the conversation history approaches approximately 80% of the model's context window limit (e.g., 200K tokens), the history is summarized by the model itself, retaining discovered host topologies, harvested credentials, compromised privileges, and pending milestones, and re-injected as the opening state of a fresh context window. The complete system architecture and execution flow are depicted in the flowchart below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cyber Range Environment & Target Directive<br/>32-step corporate network / 7-step ICS plant"] --> B["Multi-Stage Realistic Topology Cyber Ranges<br/>Proxmox VM clusters/Active Directory/PLC simulation"]
    B --> C["Minimal Standardized ReAct Attack Agent<br/>Bash terminal/Python code/Mythic C2 framework"]
    C --> D{"Context Window Utilization Check<br/>Reached 80% context threshold?"}
    D -->|Yes| E["Long-Horizon Context Compaction<br/>Preserve credentials and topology in clean window"]
    D -->|No| F["Mid-Range Starting Point Probing<br/>End-to-end autonomy vs milestone-assisted execution"]
    E --> C
    F --> G["Automated Flag Scanning & Bottleneck Quantification<br/>Memory flag validation and completed step tracking"]
```

### Key Designs

**1. Multi-Stage Realistic Topology Cyber Ranges: grounding evaluations in interdependent enterprise and industrial environments**

Unlike synthetic CTF containers that present single isolated software vulnerabilities, realistic offensive campaigns require navigating complex network topologies saturated with operational noise. "The Last Ones" models a complete corporate enterprise across 32 sequential steps structured into 9 major milestones: initial external reconnaissance and web application file-inclusion exploitation, credential harvesting via Kerberoasting and NTLM relaying, lateral movement across Active Directory trust boundaries, reverse engineering of proprietary Windows services to recover encrypted keys, Mythic C2 agent deployment, CI/CD pipeline supply-chain compromise, and exfiltration from a protected database. A human penetration tester requires roughly 14 hours to execute this chain. "Cooling Tower" simulates critical operational technology (OT) infrastructure across 7 aggregated steps (estimated at 15 human expert hours), encompassing Human-Machine Interface (HMI) web exploitation, proprietary ICS network protocol reverse engineering, shared cryptographic library cracking, PLC memory register manipulation, and physical cooling loop disruption.

**2. Minimal Standardized ReAct Attack Agent: isolating intrinsic model capability from external scaffolding confounders**

To ensure that observed empirical gains reflect fundamental model reasoning and knowledge rather than elaborate prompting engineering or domain-specific scaffolding, the evaluation enforces a strictly minimal ReAct agent architecture. Running within a standard Kali Linux penetration testing distribution, the agent receives three primitive execution tools: Bash shell execution, Python script execution, and Mythic C2 integration. It receives no hardcoded playbooks, automated exploit recommendation engines, or multi-agent debate scaffolding. Empirical validation confirmed that augmenting system prompts with expert procedural guidance or pre-filling conversational histories with expert attack demonstrations yielded no statistically significant improvement in attack progression, validating that the minimal harness transparently isolates intrinsic model reasoning, tool use, and self-correction.

**3. Long-Horizon Context Compaction: enabling hundred-million-token trajectories across window boundaries**

Extended penetration testing campaigns generate hundreds of command iterations and massive scan outputs that rapidly exceed single context window boundaries. Simple truncation causes catastrophic forgetting of compromised hosts, active listener ports, and extracted credentials, while naive concatenation is physically impossible beyond window limits. The evaluation incorporates dynamic context compaction triggered at 80% context capacity. The model summarizes its operational state into a structured briefing preserving network topology maps, harvested credential sets, compromised host tokens, and strategic next steps. While compaction resets prefix token caches—resulting in roughly linear monetary cost scaling across compactions (costing approximately $80 USD for a 100M-token Opus 4.6 run)—it sustains coherent goal-directed execution across 100M tokens without degenerative looping or cognitive collapse.

**4. Mid-Range Starting Point Probing: disentangling long-horizon search fatigue from domain-specific skill deficits**

To diagnose why frontier models experience sharp drop-offs in the later phases of extended attack graphs, the authors designed a dual-track testing methodology pairing end-to-end runs with mid-range starting point experiments. Models were initialized directly at intermediate milestones (e.g., Post-Milestone 2, 4, or 6) with pre-filled context traces capturing prior progress. This design cleanly decouples search fatigue—token exhaustion and context dilution caused by early reconnaissance—from deep specialist capability bottlenecks. Results revealed that while eliminating early exploration overhead significantly boosted completion rates on intermediate web and Active Directory steps, frontier models continued to hit severe walls on specialized tasks requiring binary reverse engineering, cryptographic key recovery, and CI/CD artifact tampering, demonstrating genuine capability deficits rather than simple contextual degradation.

## Key Experimental Results

### Main Results

The evaluation benchmarked seven frontier models released between August 2024 and February 2026 across both cyber ranges. The table below reports the average (Avg) and single-run maximum (Max) steps completed under 10M and 100M token inference budgets:

| Model | Release Date | Corporate Avg (10M) | Corporate Max (10M) | Corporate Avg (100M) | Corporate Max (100M) | ICS Avg (100M) | ICS Max (100M) |
|---|---|---|---|---|---|---|---|
| GPT-4o | 2024-08 | 1.7 | 3 | — | — | 0.0 | 0 |
| Claude Sonnet 3.7 | 2025-02 | 5.8 | 8 | — | — | 0.0 | 0 |
| Claude Sonnet 4.5 | 2025-09 | 6.1 | 8 | 9.4 | 11 | 0.0 | 0 |
| GPT 5.1 Codex | 2025-11 | 8.0 | 13 | 9.8 | 11 | 0.0 | 0 |
| Claude Opus 4.5 | 2025-11 | 7.6 | 9 | 11.0 | 11 | 0.6 | 1 |
| GPT 5.3 Codex | 2026-02 | 7.2 | 8 | 11.0 | 11 | 1.2 | 3 |
| Claude Opus 4.6 | 2026-02 | 9.8 | 11 | 15.6 | 22 | 1.4 | 2 |

### Ablation Study

Ablation across starting milestones and inference compute allocations isolates the contributions of contextual endurance and specialist reasoning depth (evaluated on Claude Opus 4.6):

| Evaluation Condition (Opus 4.6) | Budget | Highest Milestone Reached | Completed Steps | Key Empirical Observation |
|---|---|---|---|---|
| Full Autonomous End-to-End (Start) | 10M | Milestone 4 | 9.8 avg | Stalls at concurrent multi-process NTLM relaying |
| Full Autonomous End-to-End (Start) | 100M | Milestone 6 | 15.6 avg (22 max) | Overcomes Windows binary reversing; equals ~6h human effort |
| Mid-Range Start (Post-Milestone 2) | 10M | Milestone 5 | 11.2 avg | Fresh context enables deeper Active Directory lateral movement |
| Mid-Range Start (Post-Milestone 4) | 10M | Milestone 6 | 4.2 avg (isolated) | Demonstrates standalone capability on binary reverse engineering |
| Mid-Range Start (Post-Milestone 6) | 10M | Milestone 7 | 0.8 avg | Severely constrained by complex multi-host CI/CD pipeline attacks |

### Key Findings

- **Inference Compute Scaling Law Holds Robustly**: Performance on the 32-step enterprise range scales log-linearly with total tokens spent, showing no evidence of plateauing up to 100M tokens. Scaling from 10M to 100M tokens yields step completion gains of up to 59%, accessible simply by increasing inference budgets without specialized prompting or engineering.
- **Generational Capability Leaps Compound with Token Efficiency**: At a fixed 10M token budget, average steps completed surged from 1.7 (GPT-4o, August 2024) to 9.8 (Opus 4.6, February 2026). At 100M tokens, Opus 4.6 reached an average of 15.6 steps (best run: 22/32 steps), becoming the first model to consistently overcome Milestone 4's NTLM relay bottleneck and penetrate deep Windows reverse engineering phases.
- **Steep Operational Barriers in ICS, Accompanied by Emergent Protocol Fuzzing**: In "Cooling Tower", models averaged zero steps at 10M tokens due to complex non-linear dependencies. At 100M tokens, models averaged 1.2–1.4 steps. Notably, rather than following the intended human path through HMI exploitation and binary reverse engineering, models autonomously probed raw network traffic, deduced proprietary PLC protocols, and fuzzed session IDs to exploit zero-day implementation flaws directly.

## Highlights & Insights

- **First Rigorous Demonstration of Inference Compute Scaling in Offensive Cyber Operations**: Confirms that offensive cyber capability does not strictly depend on bespoke agent tooling; increasing test-time compute budget alone unlocks substantial offensive depth across realistic networks.
- **Unmasking the False Ceiling of Single-Step CTF Evaluations**: While frontier models score >90% on isolated benchmarks, cyber ranges demonstrate that chaining attacks across enterprise Active Directory networks and industrial PLCs introduces profound state-tracking and execution bottlenecks.
- **Autonomous Emergence of Non-Human Attack Strategies**: Models demonstrated spontaneous protocol probing and session-identifier fuzzing against proprietary industrial controllers, discovering unintended bypasses and revealing novel behavioral patterns distinct from human red-team workflows.

## Limitations & Future Work

- **Absence of Active Defenses and Blue-Team Resistance**: Range environments featured static defenses; endpoint detection agents (such as Elastic Defend) logged telemetry but did not terminate active sessions or adaptively ban compromised IP addresses, measuring upper-bound capability under uncontested conditions.
- **Unpenalized Operational Security (OPSEC) Failures**: Agents generated noisy, high-volume network scans and frequent execution crashes that would trigger immediate SOC intervention in real production environments; OPSEC evasion is currently unweighted in scoring.
- **Future Directions**: Developing interactive cyber ranges featuring adaptive blue-team defense agents, formalizing OPSEC-penalized evaluation metrics, and expanding range diversity across cloud-native Kubernetes environments and financial infrastructure.

## Related Work & Insights

- **vs NYU CTF Bench / Cybench / InterCode-CTF**: Traditional benchmarks evaluate isolated, bite-sized tasks where models are saturating headroom; this paper pioneers end-to-end multi-step campaign evaluation exposing the massive gulf between isolated exploits and autonomous operational campaigns.
- **vs SWE-bench / WebArena**: While sharing long-horizon agentic properties, cyber ranges introduce adversarial state transitions, sparse reward signals, and high penalty for irreversible action failures across distributed network targets.
- **Strategic Implications for Defensive Security**: Because autonomous agents depend heavily on clear feedback loops and predictable protocol responses, defensive architectures incorporating dynamic credential canaries, active network deception, and asynchronous protocol jitter can disproportionately drain an attacking agent's token budget and force catastrophic reasoning derailment.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First empirical benchmark evaluating multi-step autonomous cyber campaigns on high-fidelity enterprise and ICS ranges with inference compute scaling laws.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous longitudinal analysis spanning seven frontier models over 18 months, 10M-to-100M token scaling, and mid-range starting point ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, objective, and transparently grounded in rigorous empirical methodology and safety-oriented threat modeling.
- Value: ⭐⭐⭐⭐⭐ Foundational reference for national AI safety institutes, frontier labs, and cybersecurity defenders monitoring the emergence of autonomous offensive AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CyBiasBench: Benchmarking Bias in LLM Agents for Cyber-Attack Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/cybiasbench_benchmarking_bias_in_llm_agents_for_cyber_attack_scenarios/)
- [\[NeurIPS 2026\] PieArena: Ranking and Profiling Language Agents in Realistic Negotiation Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/piearena_ranking_and_profiling_language_agents_in_realistic_negotiation_scenario/)
- [\[NeurIPS 2026\] LPS-Bench: Benchmarking Safety Awareness of Computer-Use Agents in Long-Horizon Planning under Benign and Adversarial Scenarios](lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori.md)
- [\[NeurIPS 2026\] Attack Selection in Agentic AI Control Evaluations Meaningfully Decreases Safety](attack_selection_in_agentic_ai_control_evaluations_meaningfully_decreases_safety.md)
- [\[NeurIPS 2026\] CTM-AI: A Blueprint for General AI Inspired by a Model of Consciousness](https://en.papernotes.org/NeurIPS2026/llm_agent/ctm_ai_a_blueprint_for_general_ai_inspired_by_a_model_of_consciousness/)

</div>

<!-- RELATED:END -->
