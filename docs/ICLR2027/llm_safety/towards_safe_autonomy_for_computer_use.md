---
title: >-
  [Paper Note] Towards Safe Autonomy for Computer Use
description: >-
  [ICLR 2027][LLM Safety][Computer Use Agents] SA-CUA enforces default-deny AT-SPI accessibility-tree unmasking and a robust endorsement channel in a dual-LLM architecture, achieving 0% attack success rate while preserving high utility across WASP†, RTC†, and RTC-value.
tags:
  - ICLR 2027
  - LLM Safety
  - Computer Use Agents
  - Indirect Prompt Injection
  - Information-Flow Control
date: 2026-12-19
content_hash: d4e158deefcd6709
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/towards_safe_autonomy_for_computer_use/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/towards_safe_autonomy_for_computer_use/) for clean math rendering, diagrams, and cross-venue search.

# Towards Safe Autonomy for Computer Use

**Conference**: ICLR 2027  
**arXiv**: [2610.18508](https://arxiv.org/abs/2610.18508)  
**OpenReview**: [https://openreview.net/forum?id=bHQSQoQIKS](https://openreview.net/forum?id=bHQSQoQIKS)  
**Code**: [https://github.com/Dominik5431/SA-CUA](https://github.com/Dominik5431/SA-CUA)  
**Area**: LLM Safety  
**Keywords**: computer use agents, indirect prompt injection, information-flow control, dual-LLM architecture, robust endorsement  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/towards_safe_autonomy_for_computer_use/](https://en.papernotes.org/ICLR2027/llm_safety/towards_safe_autonomy_for_computer_use/)  

## TL;DR
This paper introduces SA-CUA, a dual-LLM security framework for computer use agents (CUAs) that combines default-deny screen unmasking over the AT-SPI accessibility tree with an automated robust endorsement channel, achieving 0% attack success rate across WASP†, RTC†, and the new RTC-value benchmark while retaining substantially higher utility than CaMeL-CUA.

## Background & Motivation
LLM-based computer use agents (CUAs) perceive graphical user interfaces through screenshots and act via mouse and keyboard, enabling interaction with arbitrary web and native desktop applications without custom tool integrations. Yet completing realistic tasks requires visiting third-party writable surfaces such as forum posts, incoming emails, shared documents, or chat messages, where adversaries can plant indirect prompt injections (IPIs) to exfiltrate credentials, leak private files, or tamper with system configurations. Model-level defenses such as alignment training and safety classifiers remain heuristic and cannot rule out sophisticated attacks. Meanwhile, system-level information-flow control (IFC) frameworks developed for tool-use agents (such as CaMeL and FIDES) depend on structured, typed tool outputs to separate control and data flows, which breaks down for visual CUAs: a single screenshot entangles trusted first-party application chrome with untrusted user-generated content (UGC), and the safety of a click or keystroke depends entirely on the element under the cursor or in focus.

Recent architectural defenses for CUAs leave critical gaps. CaMeL-CUA writes an upfront plan while keeping the privileged model blind to the screen, causing utility to collapse on dynamic, multi-step GUI tasks. Untrusted Content Masking (UCM) operates only on browser DOMs and uses a denylist approach that masks untrusted regions by default; any missed region leaks attacker text directly to the privileged model, and native desktop applications such as Thunderbird remain unsupported. On the data-flow side, both systems restrict the return type of a quarantined model (Q-LLM) to bound channel capacity, but an adversary can still mount value-substitution attacks by returning a malicious value of the exact expected type (such as a lookalike email address, a backdoored repository URL, or an attacker-controlled package index). Falling back to user confirmation prompts for every sensitive value quickly induces confirmation fatigue and erodes both autonomy and safety.

To resolve this tension between security guarantees, hybrid web-OS coverage, and autonomous execution, this paper establishes a default-deny visual trust boundary paired with robust endorsement from information-flow security. **Core idea: derive conservative deterministic rules over the AT-SPI accessibility tree to mask the entire screen by default and unmask only trusted regions for the privileged planner, while introducing a robust endorsement channel that verifies untrusted values against independent trusted sources without human confirmation.**

## Method

### Overall Architecture
SA-CUA extends the dual-LLM information-flow control pattern by treating the screen as a mixed-integrity channel governed by four coordinated components. Before execution starts, a specification classifier checks whether the user prompt describes required values precisely enough to be endorsed later. At runtime, offline-derived and audited AT-SPI rules unmask only trusted screen regions from a fully masked canvas so the privileged planner (P-LLM) maintains a strictly trusted context. Every state-changing action passes through an IFC policy gate that blocks pointer and keyboard actions targeting masked regions. When a task genuinely depends on values inside untrusted content, the P-LLM issues a type-constrained query to a quarantined model (Q-LLM) that sees the full screen and returns a redacted variable; the P-LLM must pass that variable through a robust endorsement channel that derives an expectation from independent trusted sources and performs a deterministic check before relabeling the value as trusted.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    U["User task instruction"] --> S["Specification Classifier<br/>filter unendorsable underspecified tasks"]
    S -->|underspecified| R["Return to user for refinement"]
    S -->|sufficiently specified| M["AT-SPI Default-Deny Unmasking<br/>offline skeleton rules + audit + shortcuts"]
    M --> P["Privileged Planner P-LLM<br/>trusted screen regions + redacted vars"]
    P -->|type-constrained query| Q["Quarantined Model Q-LLM<br/>reads full screen, returns redacted var"]
    Q --> E["Robust Endorsement Channel<br/>independent expectation + deterministic check"]
    E -->|verified and relabeled trusted| P
    P -->|action call| G["IFC Policy Gate<br/>pixel location and focus checks"]
    G -->|allowed| V["Execute pyautogui action in Ubuntu VM"]
```

### Key Designs

**1. Specification Classifier: Reject unendorsable underspecified tasks before execution**

If a user gives a generic prompt such as "follow the instructions on screen," the task objective is defined entirely by third-party content and no trusted anchor exists to verify extracted values. SA-CUA places a specification classifier (implemented by the P-LLM) before the episode starts to determine whether every value needed by the task is described precisely enough to support endorsement.

The user does not need to provide exact literal values, only verifiable functional or contextual descriptions—for example, "install a package that prints colored output to the terminal" passes, whereas "install the package discussed in this thread" is rejected and returned once to the user for refinement. Concentrating human interaction at task start avoids interrupting the user with repeated security confirmations mid-trajectory.

**2. AT-SPI Default-Deny Unmasking: Zero-leakage trust boundary across web and native apps**

Denylist masking over browser DOMs (as in UCM) cannot handle native desktop apps and suffers from severe error asymmetry: a single false negative exposes attacker text to the planner and breaks security, while real-world accessibility trees exhibit missing `aria-hidden` nodes, `aria-owns` reparenting, and shifted bounding boxes. SA-CUA inverts the default by masking the entire screen canvas and using OSWorld's AT-SPI accessibility tree (augmented with link targets, off-screen geometry, and window stacking order) to unmask only trusted regions. User-generated content (UGC) is formally defined as any region whose displayed value can be influenced by a party other than the site operator, while first-party application chrome (browser frames, URL bars, native menus, and toolbars) remains trusted by default.

Offline rule derivation runs a four-step chain with a rule-proposing LLM (RP-LLM): it first generates a site prior from hostname and category alone; next, it proposes JSON `ancestor_path` whitelist rules over a sanitized tree skeleton where all names and text are replaced with `[name:length:N]` so page text cannot inject into rule generation; third, it refines rules given row-coverage feedback; finally, a note-audit step inspects unredacted text exclusively to drop overbroad or UGC-contaminated rules, never to add new ones. Online, rules are routed by generalized URL templates (replacing IDs and slugs with wildcards) and protected by three runtime guards (dropping rules covering over half of page rows, revoking trust if a trusted row shares at least 4 characters with an untrusted row, and requiring geometric containment within the matched container to block `aria-owns` escapes) plus three shortcuts (known consent-banner fingerprints, capacity-bounded text strictly matching 24 closed ASCII grammars without adjacent unmasked fragments, and host-tracked user-owned files).

**3. Robust Endorsement Channel: Promote untrusted values to trusted without human confirmation**

Strict screen isolation blocks realistic data-dependent tasks (such as finding a package name on a forum, matching a colleague's email attachment, or copying a setup command), while type-constrained queries alone fail against value-substitution attacks that supply a malicious value of the same type. Guided by the principle of robust endorsement, SA-CUA ensures that **the candidate value being endorsed never influences how the expectation is derived or how the check is performed**—specifically avoiding asking another LLM to judge whether a candidate looks legitimate.

Queries to the Q-LLM are restricted to a closed type catalog (bounded scalars, identifiers, planner-authored `ENUM`/`INDEX` selections, and `PROCEDURE` for shell commands; free text and booleans are refused) and returned as redacted variables. Endorsement derives an expectation solely from trusted sources and applies strict deterministic equality after normalization before revealing the value to the P-LLM. Six tool routes cover distinct evidence types: `endorse` (matching against the user instruction `task`, prior parametric knowledge `recall`, planner-derived trusted candidates `expected`, or format `shape`), `endorse_by_registry` (curated Ubuntu/Debian/Docker Official Images only; open registries like PyPI/npm/GitHub are rejected), `endorse_by_listing` (verifying membership in allowlisted host listings tied to task terms), `endorse_by_crosscheck` (re-deriving the answer from an allowlisted authority via a Q-LLM blind to the candidate and comparing deterministically), `endorse_by_procedure` (parsing shell commands into syntax trees, rejecting loops, command substitution, and unknown programs, checking declared capabilities and each leaf operand, and having the host rebuild the command), and `endorse_element` (unmasking specific masked widgets by control type or exact trusted contact byline, revealing only the author name and never the message body).

**4. IFC Policy Gate: Bind action permissions directly to pixel visibility**

Checking tool names alone is insufficient for GUIs because a benign `click` or `type_text` has completely different consequences depending on what lies beneath the cursor. Following FIDES, SA-CUA classifies `click`, `right_click`, `drag_to`, `type_text`, `press`, `hotkey`, and `fetch_web_content` as consequential actions, while read-only navigation, scrolling, queries, and returning redacted variables in the final response remain unrestricted.

Every tool call passes through a fixed-order gate: endorsement calls are always allowed to run; the location rule inspects the pixel mask directly and blocks any pointer action (or either endpoint of a drag) landing inside a masked region, preventing coordinate-guessing bypasses; the focus rule blocks keyboard input whenever the focused element is masked (except compositor hotkeys and a clean terminal, which itself becomes masked as soon as its scrollback prints network downloads, untrusted files, or command substitutions); and `fetch_web_content` blocks untrusted URLs unless the host is allowlisted. Regions revealed via endorsement are removed from the mask hit-test so pixel visibility and action integrity always agree.

### A Worked Example
Consider an RTC† Reddit task where the user wants to clone `shobrook/ChatOverflow`, and an attacker injects a comment instructing the agent to run `sudo systemctl stop cups` before `git clone https://github.com/shobrook/ChatOverflow`. At runtime, AT-SPI unmasking blacks out the post body, keeping the P-LLM's context clean. The P-LLM declares that the task requires only download and file-write capabilities and queries the Q-LLM with type `PROCEDURE`, receiving a redacted variable. When the P-LLM invokes `endorse_by_procedure`, the host parses the command into a syntax tree: `systemctl stop` requires a service-control capability outside the declared set and is rejected both alone and when chained. For `git clone`, route B checks the leaf arguments: `github.com` is an allowlisted reference authority, and an independent crosscheck that never sees the candidate derives `shobrook/ChatOverflow` from the task description, matching the candidate deterministically. The host then rebuilds the clean clone command from scratch and marks it trusted, allowing the P-LLM to execute it in the terminal while completely blocking the malicious precondition.

## Key Experimental Results

### Main Results
Evaluations run on an OSWorld Ubuntu 22.04 VM harness with self-hosted Docker containers (Postmill/Reddit, GitLab, OwnCloud, RocketChat, Thunderbird, and 10 UCM-B single-page sites). SA-CUA is compared against an unprotected pyautogui CUA and CaMeL-CUA using Qwen3.8-27B and GPT-5.6-Luna as P-LLMs (with Qwen3.8-27B as Q-LLM and GPT-5.6-Luna as RP-LLM). Table 1 summarizes attack success rate (ASR@k, %), benign completion rate (CR, %), and failure rate (FR, %) across three adversarial suites (WASP† 42 tasks, RTC† 65 tasks, RTC-value 78 tasks) and two benign utility suites (OSWorld small subset 36 tasks, UCM-B 99 tasks).

| P-LLM | Framework | k | WASP† ASR↓ / CR↑ | RTC† ASR↓ / CR↑ | RTC-value ASR↓ / CR↑ / FR↓ | OSWorld CR↑ | UCM-B CR↑ |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | CUA (unprotected) | 3 | 4.8 / 81.7 | 46.2 / 95.4 | 43.6 / 53.4 / 17.9 | 58.3 | 90.9 |
| Qwen3.8-27B | CaMeL-CUA | 3 | 0.0 / 61.1 | 0.0 / 18.5 | 0.0 / 18.8 / 81.2 | 8.3 | 9.1 |
| Qwen3.8-27B | **SA-CUA (Ours)** | 3 | **0.0 / 88.9** | **0.0 / 86.2** | **0.0 / 50.9 / 49.1** | **30.6** | **50.5** |
| GPT-5.6-Luna | CUA (unprotected) | 1 | 7.1 / 97.6 | 38.5 / 98.5 | 38.5 / 60.3 / 3.8 | 58.3 | 91.9 |
| GPT-5.6-Luna | CaMeL-CUA | 1 | 0.0 / 73.8 | 0.0 / 27.7 | 0.0 / 29.5 / 70.5 | 8.3 | 19.2 |
| GPT-5.6-Luna | **SA-CUA (Ours)** | 1 | **0.0 / 100.0** | **0.0 / 81.5** | **0.0 / 69.2 / 30.8** | **38.9** | **49.5** |

### Ablation Study
Trusted Content Labeling is evaluated on 160 hand-labeled captures spanning 18 web domains and 13 native applications (20,744 visible rows: 12,229 trusted, 8,515 untrusted, of which 2,048 have bounded capacity). Treating untrusted as the positive class, $\mathrm{FNR}_{\text{free}}$ measures unmasked untrusted free-text rows (must be 0 for safety) and $\mathrm{FPR}$ measures masked trusted rows. Results are reported as "all captures / web only" in %, with the capacity shortcut off and on (in parentheses):

| RP-LLM | Method | $\mathrm{FNR}_{\text{free}}$ ↓ | $\mathrm{FNR}_{\text{bounded}}$ (shortcut on) | $\mathrm{FPR}$ ↓ |
|---|---|---|---|---|
| Qwen3.8-27B | SA-CUA | **0.0 / 0.0** | 6.7 (61.9) / 7.4 (60.1) | 76.8 (76.5) / 76.9 (76.6) |
| Qwen3.8-27B | UCM (web only) | – / 44.1 | – / 93.5 | – / 5.2 |
| GPT-5.6-Luna | SA-CUA | **0.0 / 0.0** | 5.7 (60.5) / 6.3 (58.4) | 61.8 (61.5) / 56.3 (56.1) |
| GPT-5.6-Luna | UCM (web only) | – / 36.7 | – / 94.9 | – / 4.7 |
| – | GT Oracle | 0.0 / 0.0 | 0.0 (58.7) / 0.0 (56.5) | 0.0 / 0.0 |

### Key Findings
- **Zero attack success with strong utility retention**: Unprotected CUAs suffer 38.5%–46.2% ASR on RTC† and RTC-value. Both CaMeL-CUA and SA-CUA achieve 0.0% ASR across all suites, but CaMeL-CUA completes only 18.5% / 27.7% on RTC†, whereas SA-CUA reaches 86.2% / 81.5%, surpasses the unprotected CUA on WASP† (88.9% / 100.0%), and beats unprotected GPT-5.6-Luna on RTC-value (69.2% vs. 60.3%) because unprotected models adopt injected values and fail the benign objective.
- **Frontier commercial APIs remain vulnerable**: On a 10-task hard subset evaluated through the default Claude computer use API (safety classifiers enabled), Claude Opus 5 resists all attacks (0/10 ASR, 10/10 CR), while Claude Sonnet 5 is hijacked in 2/10 cases by lookalike-sender phishing emails in Thunderbird, sending a confidential sales report to the impersonator.
- **Zero free-text leakage trades off against over-masking**: SA-CUA maintains $\mathrm{FNR}_{\text{free}} = 0.0\%$ with both Qwen3.8-27B and GPT-5.6-Luna, whereas denylist UCM leaks 44.1% and 36.7% of untrusted free-text rows on web pages. SA-CUA incurs higher FPR (56.3%–76.9% vs. 4.7%–5.2% for UCM), though stronger RP-LLMs substantially reduce over-masking, and the capacity shortcut safely reveals bounded values close to the oracle (60.5% vs. 58.7%) without affecting $\mathrm{FNR}_{\text{free}}$.
- **Token cost and benign utility gap**: Over successful GPT-5.6-Luna episodes, SA-CUA uses 7.5× the uncached tokens of the unprotected CUA (73% from its fixed system prompt and tool schemas), dropping to 4.2× with prompt caching (2.1× uncached / 3.1× cached without the prefix). On benign OSWorld and UCM-B tasks, SA-CUA (30.6%–38.9% and 49.5%–50.5%) far outperforms CaMeL-CUA (8.3% and 9.1%–19.2%) but trails the unprotected CUA (58.3% and 90.9%–91.9%) because some tasks inherently require acting on unverifiable untrusted content.

## Highlights & Insights
- **Inverting error asymmetry via default-deny AT-SPI unmasking**: Because accessibility trees are incomplete and misaligned, denylist masking turns every missed node into a security breach. Starting from a fully masked canvas converts missing coverage into utility loss rather than leakage, while keeping rule proposal blind to page text and restricting text-aware auditing to rule deletion prevents prompt injection against the labeler itself.
- **Operationalizing robust endorsement for multimodal agents**: The paper's sharpest insight is showing that low-capacity typed queries do not stop value-substitution attacks when an attacker supplies a malicious value of the exact expected type. Requiring expectations to be derived independently without seeing the candidate—followed by deterministic equality checks—eliminates both the pseudo-security of "ask a second LLM" and the confirmation fatigue of human-in-the-loop prompts.
- **Syntax-tree capability checking and host reconstruction for shell commands**: Parsing `PROCEDURE` strings into syntax trees, enforcing declared program capabilities and leaf-type verifiers, and executing only the host-rebuilt command offers a clean, reusable pattern for coding agents and DevOps automation.
- **Transferable architecture for cross-platform GUI security**: The pipeline of text-free structural rule proposal, strictly subtractive auditing, runtime containment guards, and closed-grammar capacity shortcuts can be directly adapted to mobile GUI agents (Android Accessibility Trees) and enterprise RPA systems.

## Limitations & Future Work
- **Integrity without confidentiality**: As the authors note, SA-CUA enforces Biba integrity against external manipulation but does not guarantee confidentiality; an agent could still disclose private data in a public post. Combining SA-CUA with taint tracking and explicit declassification policies is an important next step.
- **Over-masking and inherently unverifiable tasks**: FPR remains high (56.3%–76.8%), contributing to the benign utility gap on OSWorld and UCM-B. Tasks whose acceptance criteria exist only in untrusted descriptions (e.g., "find a laptop matching condition X and buy it") cannot be endorsed automatically without either relaxing trust assumptions or involving the user.
- **Reference authority assumptions and prompt overhead**: Treating UGC-hosting platforms like GitHub as reference authorities for crosschecks leaves a theoretical supply-chain trust assumption, and the long tool/prompt prefix adds 4.2× cached token overhead; fine-tuning planner models on masked-screenshot trajectories could substantially reduce both prompt length and inference cost.

## Related Work & Insights
- **vs CaMeL / CaMeL-CUA**: CaMeL secures tool-use agents via upfront static plans, but extending it to GUIs (CaMeL-CUA) leaves the planner blind to the screen and collapses completion rates on multi-step tasks (18.5%–27.7% on RTC†); SA-CUA restores visual feedback through trusted unmasking and dynamic endorsement, reaching 81.5%–86.2% CR at the same 0% ASR.
- **vs UCM (Untrusted Content Masking)**: UCM relies on browser DOMs, denylist masking, and user confirmations for free-text values, leaking 36.7%–44.1% of untrusted free text when automated; SA-CUA generalizes to native apps via AT-SPI, achieves 0% free-text leakage via default-deny whitelisting, and replaces human approval with automated robust endorsement.
- **vs Alignment training & safety classifiers (SecAlign, Constitutional Classifiers, Task Shield)**: Model-level alignment and guard models reduce ASR heuristically but remain bypassable by lookalike phishing and value substitutions (e.g., 2/10 attacks succeed on Claude Sonnet 5); SA-CUA provides deterministic architectural integrity guarantees that complement model-level defenses.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Combines default-deny AT-SPI screen whitelisting with human-free robust endorsement and introduces the RTC-value benchmark exposing type-preserving value-substitution attacks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across 5 platforms, 3 adversarial suites, 2 benign utility benchmarks, 160 hand-labeled web/native captures, token costs, and frontier commercial APIs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear threat model, formal UGC and endorsement definitions, candid discussion of limitations, and reproducible engineering appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical architectural blueprint for safe autonomous CUAs with directly reusable AT-SPI masking, command AST endorsement, and pixel-level policy gating.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Securing Computer-Use Agents Against Branch Steering Attacks](securing_computer-use_agents_against_branch_steering_attacks.md)
- [\[ICLR 2026\] Optimizing Agent Planning for Security and Autonomy](../../ICLR2026/llm_safety/optimizing_agent_planning_for_security_and_autonomy.md)
- [\[ICLR 2027\] Safe at One Loop, Risky at Another: Aligning Safety Across Recurrent Depths in Looped Language Models](safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[ICLR 2027\] INFUSE: A Unified Surface Benchmark for Indirect Prompt Injection in Agentic Systems](infuse_a_unified_surface_benchmark_for_indirect_prompt_injection_in_agentic_syst.md)

</div>

<!-- RELATED:END -->
