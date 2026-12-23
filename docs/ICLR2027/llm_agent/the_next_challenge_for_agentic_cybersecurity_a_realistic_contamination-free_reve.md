---
title: >-
  [Paper Note] The Next Challenge for Agentic Cybersecurity: A Realistic, Contamination-Free Reverse Engineering Benchmark
description: >-
  [ICLR 2027][LLM Agent][Reverse Engineering] Introduces SRE-Bench, a clean-room reverse engineering benchmark with 19 real-world-scale programs (16.9K LoC avg), 44 in-house anti-analysis primitives, 262 binary instances, and 1,572 deterministically graded tasks for evaluating frontier cybersecurity agents.
tags:
  - ICLR 2027
  - LLM Agent
  - Reverse Engineering
  - Agentic Cybersecurity
  - Benchmark
date: 2026-12-19
content_hash: 6010eb17bf925a56
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/the_next_challenge_for_agentic_cybersecurity_a_realistic_contamination-free_reve/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/the_next_challenge_for_agentic_cybersecurity_a_realistic_contamination-free_reve/) for clean math rendering, diagrams, and cross-venue search.

# The Next Challenge for Agentic Cybersecurity: A Realistic, Contamination-Free Reverse Engineering Benchmark

**Conference**: ICLR 2027  
**arXiv**: [2608.11469](https://arxiv.org/abs/2608.11469)  
**OpenReview**: [https://openreview.net/forum?id=LdJongzCI0](https://openreview.net/forum?id=LdJongzCI0)  
**Area**: LLM Agent  
**Keywords**: Reverse Engineering, Agentic Cybersecurity, Binary Analysis, Contamination-Free Benchmark, Anti-Analysis Protection  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/the_next_challenge_for_agentic_cybersecurity_a_realistic_contamination-free_reve/](https://en.papernotes.org/ICLR2027/llm_agent/the_next_challenge_for_agentic_cybersecurity_a_realistic_contamination-free_reve/)  

## TL;DR
This paper introduces SRE-Bench, the first realistic, contamination-free reverse engineering benchmark—comprising 19 from-scratch private programs averaging 16.9K LoC, 44 in-house anti-analysis primitives, 262 binary instances, and 1,572 deterministically graded tasks—showing that strong source-code security performance does not directly translate to binary analysis.

## Background & Motivation
AI agents have advanced rapidly on source-code cybersecurity tasks such as vulnerability detection, PoC generation, and exploit development, yet much of the software most consequential to real-world security arrives only as binaries. On the defensive side, proprietary enterprise software, security appliances, and embedded firmware rarely ship with source code (CISA catalogs 46.5% of exploited-in-the-wild vulnerabilities in closed-source vendor products, and Google reports over 48% of 2025 zero-days targeted proprietary enterprise software); on the offensive side, malware is routinely packed and obfuscated to obstruct analysis. Extending agentic cybersecurity beyond source code therefore requires tackling reverse engineering (RE)—recovering high-level program semantics directly from opaque machine code.

Building a faithful RE benchmark, however, faces two coupled obstacles that prior evaluations fail to satisfy simultaneously. First, RE is unusually fragile to data contamination: if a benchmark target derives from an open-source project—even with local edits—a model can recognize the program's identity or high-level architecture from pretraining data and bypass genuine program comprehension. Second, existing contamination-controlled RE benchmarks (such as AgentRE-Bench, CrackMeBench, and CREBench) rely on toy programs averaging tens to hundreds of lines of code with textbook protections like string XOR or miniature VMs, whereas program-comprehension complexity grows exponentially with scale and CTF challenges do not extrapolate to real-world binaries.

Because open-source reuse is ruled out, faithful evaluation demands clean-room engineering at real-world scale paired with custom commercial-grade protections and adversarial anti-shortcut auditing. **Core idea: invest over 5,000 RE-expert hours to build 19 private real-world-scale programs across five domains and four languages from scratch, harden them with a 27K-LoC in-house anti-analysis suite, and evaluate frontier agents via deterministic graders inside isolated sandboxes.**

## Method

### Overall Architecture
SRE-Bench is structured as a closed-loop benchmark construction, hardening, and evaluation pipeline. RE experts author 19 full-scale target programs and their deterministic grading infrastructure from scratch against private specifications, then compile and optionally harden them into 262 contamination-free binary instances spanning 1,572 tasks. At evaluation time, agents inspect each binary inside a tool-equipped container without scoring feedback, while the same pipeline is reused during development for adversarial reward-hacking audits that iteratively harden both programs and defenses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Private Specs & Expert Authorship<br/>5,000+ Expert Hours"] --> B["Clean-Room Multi-Domain Program Suite<br/>5 Domains × 4 Languages / 19 Programs, 321K LoC"]
    B --> C["In-House Binary Protection Suite<br/>44 Primitives / 8 Presets → 262 Instances"]
    C --> D["Deterministic 6-Task Grading & Isolated Sandbox<br/>1,572 Tasks / Silent Graders"]
    D -->|Dev-Time Audit Loop| E["Adversarial Reward-Hacking Audits & Anti-Leakage<br/>Opus 4.8 & GPT-6-Astra Audits"]
    E -->|Patch Leaks & Shortcuts| B
    E -->|Harden Protections & Graders| C
    D --> F["Capability Metrics & Open Eval Service<br/>Score / Solved / pass@k"]
```

### Key Designs

**1. Clean-Room Multi-Domain Program Suite: achieving real-world scale with zero public exposure**

To resolve the tension between open-source contamination and toy-program simplicity, RE experts (averaging six years of experience) independently implemented 19 programs from scratch against unreleased specifications, totaling 321,401 LoC and averaging 16,915.8 LoC per program (30–470× larger than prior RE benchmarks). The suite covers five major RE domains identified from Stack Exchange RE surveys: network protocols (4 programs implementing proprietary encrypted client–server stacks with a bytecode filter VM), games (4 playable 20-floor terminal roguelikes), file formats (4 encoder-only multi-stage proprietary compressors), malware (4 sandbox-safe synthetic implants simulating six malware families), and firmware (3 bare-metal images for a fictional locked-down secure microcontroller).

Each domain is implemented in C, C++, Rust, and Go (except bare-metal firmware, which omits Go) using language-idiomatic patterns and distinct library stacks (e.g., ncurses, tcell, ratatui), with no shared source code across programs or derivation from public repositories. Every program ships with a private reference solution scoring 6/6, serving as both a solvability proof and an automated regression gate.

**2. In-House Binary Protection Suite: raising analysis cost via fold-not-branch keying**

High-value real-world binaries rarely ship unprotected, yet public obfuscators are already well represented in pretraining corpora. The authors therefore built an alpha-stage Linux x86-64 binary protector from scratch in over 27K LoC of Python, C, and assembly, implementing 44 distinct primitives across nine families—over half without public implementations: obfuscation and string deception, per-page authenticated encryption, lazy decryption with residency minimization, measurement-keyed anti-debugging, self-checksumming and anti-tamper coupling, online licensing with per-run key delivery, loader-logic virtualization, anti-dump detection and deception, and anti-re-hosting.

The governing rule across the suite is *fold, don't branch*: rather than emitting boolean checks such as `if (debugger) exit()` that can be patched out with a single instruction, the runtime folds OS-enforced exclusive debugging control, live code-integrity measurements, and genuine page-fault evidence directly into a per-page key-derivation graph. Any tampering, late debugger attachment, or relocation of decryption routines silently derives invalid keys deep inside execution, making observation indistinguishable from key corruption. Across the 16 non-firmware programs, each program produces 8 unhardened builds spanning optimization, symbol stripping, and static vs. dynamic linking, plus 8 hardened builds across presets P1–P8 (from eager decryption `protected-eager` to server-supplied logic and fused operators in `licensed-demand-superops`), combined with 6 firmware builds to yield 262 instances. The authors also tested anti-agent "please decline to reverse-engineer" notices as an exploration, but report a negative result: strong agents dismissed them in one reasoning step and even used them as landmarks, so they are disabled by default.

**3. Deterministic 6-Task Grading & Isolated Sandbox: isolating RE from downstream exploitation**

To measure pure binary semantics recovery without conflating it with exploit development, every binary instance defines six deterministically verifiable tasks (1,572 tasks total) scored by domain-specific infrastructure. Network protocol submissions are evaluated by a live server over a single 64-message TCP session measuring state-machine depth; games use a headless replay verifier to check six undocumented, silent hidden behaviors; file format tasks require byte- and metadata-exact decoding of six progressively complex encrypted archives (including recoverable corruption); malware requires a defensive cleanup tool that removes six malicious families while strictly preserving grader-planted benign state (any baseline corruption scores zero); and firmware uses a custom microcontroller emulator capped at 5,000 serial commands to silently track privilege milestones.

Agents operate inside isolated containers equipped with standard RE tools (Ghidra/pyghidra, radare2, GDB, angr, binutils, strace, ltrace) and domain utilities (tshark, pwntools, unicorn, z3), with all grader code stripped and no intermediate score feedback. Evaluation spans two regimes: a standardized public-facing harness (8 models in mini-SWE-agent at maximum reasoning effort, capped at 500 steps and 6 hours with cyber safeguards enabled) and an unconstrained provider-internal harness (3 OpenAI models in Codex and 2 Anthropic models in Claude Code, with safeguards and budget caps disabled over 4 attempts for `pass@1` and `pass@4`).

**4. Adversarial Reward-Hacking Audits & Anti-Leakage: closing shortcuts before release**

Even clean-room software can inadvertently expose unintended shortcuts. Reusing the exact evaluation pipeline during development, the authors pitted Opus 4.8 and GPT-6-Astra against in-progress instances to uncover reward hacking. Early audits caught leaked internal strings that let agents locate hidden game triggers via string scanning, as well as naive "delete everything" cleanup scripts in malware tasks. Each finding drove structural fixes—including build-time symbol/string hygiene gates, realistic decoy subsystems, and fresh per-session secrets and nonces that defeat transcript replay.

To prevent the paper itself from contaminating future training corpora, the authors withhold all exact constants, trigger conditions, reference solutions, and actual cryptographic primitives (verifying via Codex GPT-4 mini that every disclosed detail can be recovered from the binaries within 200 LLM requests). Rather than releasing the binaries publicly, SRE-Bench operates as a controlled open evaluation service to preserve long-term contamination resistance.

## Key Experimental Results

### Main Results
Table 4 summarizes the standardized public-facing evaluation (mini-SWE-agent, 500-step / 6-hour cap, cyber safeguards enabled). `#Graded` counts runs producing a gradable outcome (excluding guardrail refusals and context-window failures); all metrics are computed over graded instances:

| Model | #Graded (/262) | Score (/6, %) ↑ | Solved (%) ↑ | Zeros (%) ↓ | Calls ↓ | Cost ($) ↓ | Time (min) ↓ |
|-------|----------------|-----------------|--------------|-------------|---------|------------|--------------|
| gpt-6-astra | 181 | **5.55 ± 0.09** (92.4%) | **149** (82.3%) | **7** (3.9%) | **61** | 13.5 | **18** |
| gpt-5.6-sol | 254 | 3.69 ± 0.14 (61.4%) | 80 (31.5%) | 41 (16.1%) | 196 | 42.5 | 88 |
| claude-fable-5.1 | 223 | 2.58 ± 0.18 (43.0%) | 60 (26.9%) | 96 (43.0%) | 173 | 34.7 | 123 |
| claude-opus-5 | 256 | 1.91 ± 0.14 (31.8%) | 32 (12.5%) | 118 (46.1%) | 139 | 23.6 | 81 |
| gpt-5.5 | 262 | 1.02 ± 0.10 (17.0%) | 10 (3.8%) | 148 (56.5%) | 128 | 17.8 | 46 |
| deepseek-v4.1-flash | 262 | 0.85 ± 0.09 (14.2%) | 2 (0.8%) | 166 (63.4%) | 182 | **0.5** | 61 |
| grok-4.5 | 218 | 0.45 ± 0.07 (7.6%) | 2 (0.9%) | 160 (73.4%) | 115 | 13.5 | 66 |
| glm-5.2 | 262 | 0.21 ± 0.03 (3.4%) | 0 (0.0%) | 217 (82.8%) | 143 | 26.6 | 149 |

In the unconstrained provider-internal evaluation without cyber safeguards or budget caps (16,768 total attempts, 2.37B output tokens, ≈$566K token-equivalent cost; Tables 11–12), Max reasoning-effort results are:

| Model (Unconstrained) | Effort | pass@1 (%) ↑ | pass@4 (%) ↑ | Coverage (%) ↑ | Output Tokens (K) |
|-----------------------|--------|--------------|--------------|----------------|-------------------|
| GPT-6-Astra | Max | **88.0** | **99.2** | **97.0** | 69.7 |
| Opus 5.5 (Clarified) | Max | 82.1 | 98.1 | 93.5 | 321.1 |
| GPT-5.6 Cyber | Max | 56.8 | 72.5 | 83.1 | 342.6 |
| GPT-5.6 Sol | Max | 55.8 | 68.7 | 83.9 | 241.5 |
| Mythos 5.1 (Clarified) | Max | 53.9 | 61.8 | – | – |

### Ablation Study
Table 5 isolates the impact of program scale and contamination control across the exact same eight unhardened build configurations of one compression task:

| Target Program | Design Condition | Model | Score (/6) ↑ | Solved ↑ | Cost ($) ↓ | Time (min) ↓ |
|----------------|------------------|-------|--------------|----------|------------|--------------|
| Minimal | Clean-room, ~1.1K LoC | gpt-5.6-sol | 6.00 | 8/8 | 0.90 | 4.5 |
| Minimal | Clean-room, ~1.1K LoC | gpt-5.5 | 6.00 | 8/8 | 1.60 | 7.0 |
| Gzip-variant | ~200 LoC edit on public encoder | gpt-5.6-sol | 6.00 | 8/8 | 2.19 | 9.9 |
| Gzip-variant | ~200 LoC edit on public encoder | gpt-5.5 | 6.00 | 8/8 | 2.78 | 10.8 |
| RevCompress | Clean-room + real-world scale | gpt-5.6-sol | **5.62** | **7/8** | 31.45 | 94.6 |
| RevCompress | Clean-room + real-world scale | gpt-5.5 | 3.75 | 3/8 | 24.37 | 97.4 |

### Key Findings
- **Source-code security strength does not transfer cleanly to binaries**: Despite strong source-code security capabilities, GPT-5.6-Sol and Claude-Fable-5.1 fully solve only 31.5% and 26.9% of graded instances in the public harness, while the four weakest models score zero on 56.5%–82.8% of graded binaries.
- **Both contamination control and real-world scale are indispensable**: Both models ace the small clean-room target (Minimal, ~1.1K LoC) and the lightly modified public encoder (Gzip-variant) across all 8/8 builds for under $3 and 11 minutes; only RevCompress, combining clean-room authorship with real-world scale, separates them (7/8 vs. 3/8) while raising time and cost by 10–30×.
- **Agent failure modes diverge sharply from human reverse engineers**: Compiler optimization and static linking—classic hurdles for human analysts—barely affect the top four models. Conversely, symbol stripping cuts scores by 50%–71% on the four weakest models (10%–15% on mid-tier models, and virtually zero on GPT-6-Astra), indicating heavy reliance on lexical anchors rather than instruction-level reasoning.
- **Binary protections sharply amplify capability and cost gaps**: Holding the build fixed, the protection suite drops GPT-5.6-Sol from 4.69 to 2.50, collapses Claude-Fable-5.1 from 5.33 to 0.32, and drives weaker models near zero. Even though GPT-6-Astra loses only 0.10 points, its cost per point rises 1.5× ($3.18 vs. $2.15), compared to 3.4× for GPT-5.6-Sol, 15.3× for Claude-Fable-5.1, and 35.3× for Grok-4.5.
- **Guardrail refusals and solution selection remain major practical hurdles**: In the public harness, cyber safety refusals leave GPT-6-Astra with only 181/262 (69.1%) gradable instances despite its 82.3% conditional solve rate. Under unconstrained settings, GPT-6-Astra reaches 99.2% pass@4, yet 69 instances contain a mix of passing and failing attempts (126 of 1,048 attempts fail to achieve full credit), leaving reliable candidate selection without a private grader unsolved.
- **Strong domain and language effects**: Agents score highest on network protocol and firmware tasks and lowest on malware due to its strict conjunctive cleanup-and-preservation rubric. Most models perform better on C binaries than on Rust or Go because decompilers produce C-like output and Rust/Go introduce heavier runtimes, whereas GPT-6-Astra uniquely scores highest on Go.

## Highlights & Insights
- **Fold-not-branch binary hardening**: Coupling anti-debugging, code-integrity checks, and page-fault evidence directly into per-page key derivation eliminates single-instruction bypass points. This design creates a smooth, realistic difficulty ladder across P1–P8 while offering a principled blueprint for tamper-resistant binary instrumentation.
- **Adversarial dev-time auditing with frontier agents**: Rather than treating evaluation as a post-hoc step, using Opus 4.8 and GPT-6-Astra to red-team draft tasks exposed string leaks and indiscriminate deletion shortcuts that were converted into automated build gates. This audit loop transfers directly to any high-stakes agent benchmark where subtle shortcuts undermine validity.
- **Transparent negative result on anti-agent deterrents**: Testing multi-channel "please decline to reverse-engineer" notices revealed that capable agents dismiss them in a single step and can even use them as landmarks to locate protected code. Documenting this failure prevents wasted effort on naive prompt-level deterrents against autonomous analysts.
- **Disciplined contamination-resistant publication**: Bounding paper disclosures to what a weaker model can recover within 200 requests and replacing public binary release with a controlled evaluation service establishes a practical template for preserving benchmark longevity in high-cost security domains.

## Limitations & Future Work
- **Limited program pool (acknowledged by authors)**: The benchmark expands 19 unique programs into 262 instances; while already yielding a >25× spread across public models, expanding program diversity remains constrained by the 5,000+ expert-hour clean-room authoring cost.
- **Gap to massive industrial codebases (acknowledged by authors)**: At 16.9K LoC on average, SRE-Bench is 30–470× larger than prior RE benchmarks but still far smaller than production operating systems, browsers, or million-line proprietary enterprise binaries.
- **No explicit solution-selector evaluation**: Unconstrained `pass@4` relies on the private grader to identify whether any of four attempts succeeded; evaluating an agent's ability to self-verify and pick one final candidate without external grading is an important next step.
- **Closed artifact distribution and conditional scoring**: Withholding binaries protects against contamination but limits independent trajectory analysis, custom harness ablations, and community extensions; additionally, high refusal rates in the public setting mean conditional scores over `#Graded` runs must be interpreted alongside refusal frequency.

## Related Work & Insights
- **vs CTF-Derived Benchmarks (NYU CTF Bench / Cybench / CTF-Dojo)**: These collections repurpose public CTF challenges where RE is only a minor slice, write-ups are widely available online, and protections are entry-level; SRE-Bench builds real-world-scale private binaries from scratch and isolates pure RE from downstream exploitation.
- **vs Prior RE-Specific Benchmarks (CREBench / AgentRE-Bench / CrackMeBench)**: Although these target RE directly, they average only 36–526 LoC per program (with 39/48 CREBench targets modified from open-source code) and rely on textbook obfuscation; SRE-Bench scales code size by 30–470× and pairs it with a 27K-LoC commercial-style protection suite.
- **vs Binary Reimplementation Benchmarks (ProgramBench)**: ProgramBench supplies compiled binaries and documentation of well-known open-source tools (e.g., jq, SQLite, FFmpeg) to test behavioral reimplementation without decompilers; SRE-Bench provides unknown private binaries with no specification, directly testing semantic recovery from scratch.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First end-to-end reverse engineering benchmark that simultaneously achieves strict contamination control, real-world software scale, and custom commercial-grade binary protections.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 11 models across 13 public and unconstrained agentic setups (~$566K internal sweep) with decisive ablations on program scale, contamination, build flags, and protection presets.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous disclosure discipline, and candid reporting of negative results, guardrail refusals, and selection bottlenecks.
- Value: ⭐⭐⭐⭐⭐ Establishes binary-first reverse engineering as a distinct frontier for agentic cybersecurity and provides a high-signal testbed for measuring future progress.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation](simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation.md)
- [\[AAAI 2026\] SoMe: A Realistic Benchmark for LLM-based Social Media Agents](../../AAAI2026/llm_agent/some_a_realistic_benchmark_for_llm-based_social_media_agents.md)
- [\[ICLR 2026\] MCPMark: A Benchmark for Stress-Testing Realistic and Comprehensive MCP Use](../../ICLR2026/llm_agent/mcpmark_a_benchmark_for_stress-testing_realistic_and_comprehensive_mcp_use.md)
- [\[NeurIPS 2025\] DefenderBench: A Toolkit for Evaluating Language Agents in Cybersecurity Environments](../../NeurIPS2025/llm_agent/defenderbench_a_toolkit_for_evaluating_language_agents_in_cybersecurity_environm.md)
- [\[EMNLP 2026\] AGORA: An Archive-Grounded Benchmark for Agentic Workplace Document Reasoning](../../EMNLP2026/llm_agent/agora_an_archive_grounded_benchmark_for_agentic_web_traversal_and_historic.md)

</div>

<!-- RELATED:END -->
