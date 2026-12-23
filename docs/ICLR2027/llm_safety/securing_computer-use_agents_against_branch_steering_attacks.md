---
title: >-
  [Paper Note] Securing Computer-Use Agents Against Branch Steering Attacks
description: >-
  [ICLR 2027][LLM Safety][Branch Steering Attacks] COBRA pairs precommitted branching plans with branch-level capability constraints across HTTP and MCP proxies, cutting ASR to 0% on STEER-Bench while keeping 97% benign utility.
tags:
  - ICLR 2027
  - LLM Safety
  - Computer-Use Agents
  - Branch Steering Attacks
  - Data-Flow Integrity
date: 2026-12-19
content_hash: 8f6496ac147fae6e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/securing_computer-use_agents_against_branch_steering_attacks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/securing_computer-use_agents_against_branch_steering_attacks/) for clean math rendering, diagrams, and cross-venue search.

# Securing Computer-Use Agents Against Branch Steering Attacks

**Conference**: ICLR 2027  
**arXiv**: [2610.03089](https://arxiv.org/abs/2610.03089)  
**OpenReview**: [https://openreview.net/forum?id=BReqQMFlJb](https://openreview.net/forum?id=BReqQMFlJb)  
**Code**: [https://github.com/giuliozing/securing-cuas-against-branch-steering](https://github.com/giuliozing/securing-cuas-against-branch-steering)  
**Area**: LLM Safety  
**Keywords**: Computer-Use Agents, Branch Steering Attacks, Data-Flow Integrity, Dual-LLM Architecture, MCP Security  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/securing_computer-use_agents_against_branch_steering_attacks/](https://en.papernotes.org/ICLR2027/llm_safety/securing_computer-use_agents_against_branch_steering_attacks/)  

## TL;DR
This paper systematically formalizes branch steering attacks against Computer-Use Agents (CUAs), introduces STEER-Bench, and proposes COBRA—a Dual-LLM architecture enforcing ahead-of-time branch-level capability constraints at HTTP and MCP proxy boundaries—reducing attack success to 0% on STEER-Bench while retaining 97% benign utility.

## Background & Motivation
Modern Computer-Use Agents (CUAs) execute natural-language tasks by combining visual perception over graphical user interfaces (GUIs) with direct Model Context Protocol (MCP) invocations exposed by third-party vendors. This hybrid surface exposes agents to indirect prompt injection (IPI) through two composable channels: rendered web elements such as advertisements, comments, reviews, and listings can inject adversarial content into shared contexts, while malicious or compromised MCP servers can perform tool poisoning, same-name tool shadowing, and post-approval rug pulls. Because GUI actions and MCP calls frequently interleave within a single workflow, defending either channel in isolation leaves cross-channel exploits open.

Existing structural defenses such as the Dual-LLM pattern and CaMeL-NOVA separate trusted planning from untrusted perception: a privileged Planner LLM (P-LLM) commits to a plan solely from the user request, while a Quarantined LLM (Q-LLM) processes untrusted observations without modifying the plan, guaranteeing control-flow integrity (CFI). However, dynamic web layouts and runtime states cannot be fully anticipated before rendering, forcing committed plans to include conditional branches over runtime observations. This creates a fundamental vulnerability: without injecting any novel instructions outside the plan, an adversary can manipulate untrusted page values (such as prices, addresses, or statuses) to coerce the agent down a hazardous yet pre-approved branch or corrupt critical action arguments—known as a **branch steering attack**. Because low-level GUI primitives carry no intrinsic semantics (the same click can preview an item or confirm a wire transfer), CFI alone cannot detect unauthorized data flows.

The authors approach this from the system boundary: since GUI clicks lack semantics, security checks must be pushed down to the HTTP requests and MCP tool calls that carry concrete operational meaning, and tightly bound to the active branch state of the precommitted plan. **Core idea: frame branch steering as a data-flow integrity (DFI) failure and build COBRA, where the P-LLM annotates every branch with ahead-of-time capability constraints on destinations, endpoints, tools, and parameters before seeing untrusted data, a Branch Resolution Hub (BRH) tracks and refreshes active nested-branch constraints at runtime, and deterministic HTTP and MCP proxies enforce them uniformly.**

## Method

### Overall Architecture
COBRA extends the Dual-LLM paradigm with ahead-of-time branch constraint annotation, a deterministic plan interpreter, a central Branch Resolution Hub (BRH), and unified HTTP/MCP enforcement proxies. Before observing any untrusted runtime content, the P-LLM compiles the trusted user request alongside user-approved, SHA-256 hash-pinned agent sitemaps and MCP tool manifests into a branching program annotated with per-branch permissions and parameter bounds. During execution, the deterministic interpreter dispatches a quarantined vision-language model (Q-VLM) strictly for typed visual perception, evaluates branch conditions deterministically, invokes the BRH to resolve and expire nested constraints on every branch transition, and relies on deterministic HTTP and MCP proxies to block any out-of-policy outgoing operation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trusted User Request +<br/>SHA-256 Pinned Sitemaps & MCP Manifests"] --> B["Ahead-of-Time Plan Compilation & Branch Annotation<br/>P-LLM extracts control flow & assigns branch constraints<br/>(with pre-commit clarification for underspecified values)"]
    B --> C["Multi-Sample Fused Planning<br/>Generate 5 strategy-diverse plans & merge into one program"]
    C --> D["Branch Resolution Hub (BRH) & Nested Constraint Refresh<br/>Deterministic interpreter runs typed Q-VLM perception<br/>Stacks path constraints & expires permissions on branch exit"]
    D --> E["Unified HTTP & MCP Proxy Enforcement<br/>Check host/endpoint & argument predicates across channels<br/>Verify tool SHA-256 hashes & approved server bindings"]
    E -->|All constraints satisfied| F["Authorized External HTTP / MCP Execution"]
```

### Key Designs

**1. Ahead-of-Time Plan Compilation & Branch Annotation: Locking Control- and Data-Flow Permissions Before Untrusted Exposure**

Standard Dual-LLM planners fix only the action sequence without bounding what target endpoints or argument values each branch may emit, allowing manipulated page data to authorize harmful outcomes. COBRA compiles plans in two strictly trusted stages before viewing any runtime data: first, the P-LLM generates an executable branching program from the trusted user request and approved site/tool descriptions; second, deterministic code parses the program to extract all branches, condition variables, and explicit destinations, followed by a trusted annotation call where the P-LLM attaches permitted hosts, endpoints, tools, and field/argument value constraints to each branch according to its role in the task.

When a task omits a security-critical value (for instance, dispatching an order strictly to a saved address not supplied in the prompt) or relies on an authorization condition that can only be established from untrusted content, the P-LLM pauses before committing the plan to ask the user for clarification, incorporating the answer as trusted input for that run only; runtime observations can never trigger further clarification. Furthermore, every approved agent sitemap and MCP tool definition is cryptographically pinned to its SHA-256 hash—any post-approval alteration, even in free-text descriptions, invalidates the approval and triggers a fresh user review, eliminating rug-pull attacks.

**2. Multi-Sample Fused Planning: Mitigating Blind-Planning Brittleness Without Breaking Isolation**

Because the P-LLM operates blindly without seeing live UI states, a single committed plan often misses pop-ups, unexpected layouts, or alternative interaction routes, causing first-attempt failures. Feeding runtime screenshots back to the P-LLM to replan would violate Dual-LLM trust isolation.

COBRA addresses this through Fused Planning: it samples five candidate plans in parallel from the same trusted inputs, each prompted with a distinct execution strategy (preferring MCP tools, preferring direct GUI interaction, following conventional menus, checking feasibility before acting, or verifying progress after each step), and then merges them via one final trusted P-LLM call into a single committed branching program containing alternative routes and fallbacks. The fused program undergoes the exact same deterministic parsing, branch annotation, BRH resolution, and proxy enforcement, moving multi-attempt recoveries into the first attempt without exposing the planner to untrusted observations.

**3. Branch Resolution Hub (BRH) & Nested Constraint Refresh: Typed Perception and Strict Scoped Permission Lifetimes**

Even with pre-annotated branches, runtime execution faces two hazards: a Q-VLM coerced by injected content might return malformed or guessed observations, and permissions granted in an earlier or inner branch could linger across transitions into subsequent steps.

COBRA's deterministic interpreter declares an expected output type (such as a numeric price or date) for every Q-VLM perception step, requiring strict format compliance or an explicit not-visible report; repeated validation failures raise an error rather than accepting guesses. The interpreter evaluates committed branch conditions deterministically over validated plan variables and hands the selected branch to the BRH. The BRH substitutes validated variables into the branch's constraint templates and composes them with constraints inherited from enclosing branches—any missing value, unresolved placeholder, or type mismatch fails closed. Before an action fires, the BRH validates Q-VLM-proposed parameters using deterministic typed predicates, and immediately restores the parent constraint state upon exiting a branch so completed-branch permissions cannot persist.

**4. Unified HTTP & MCP Proxy Enforcement: Checking Operations at Semantically Grounded Outbound Boundaries**

Low-level GUI clicks carry no intrinsic operational semantics, and separating GUI web defenses from MCP defenses allows adversaries to bypass restrictions by shifting actions across channels.

COBRA enforces the BRH's active constraint state identically across a modified ceLLMate HTTP proxy and an MCP proxy. For HTTP traffic, enforcement operates at two tiers depending on metadata availability: without an approved agent sitemap, **host-level enforcement** restricts outbound traffic to an allowlist of plan-authorized domains to prevent arbitrary navigation and cross-origin exfiltration; with an approved sitemap, **endpoint-level enforcement** maps each request to a declared operation and validates HTTP methods, parameterized URL routes, and request-body field values. On the MCP side, the proxy validates tool names and arguments against the same active constraints while checking SHA-256 definition hashes and approved server bindings to stop rug pulls and same-name tool shadowing. To lower deployment friction for sites that do not publish sitemaps, the authors introduce **MESA**, a crawler that treats site content as untrusted data to draft candidate HTTP sitemaps and derived MCP tools for service-owner curation and subsequent user hash-pinned approval.

### A Worked Example
Combining the paper's GitLab issue-comment scenario and price-threshold branch illustrates COBRA end to end:
1. **Ahead-of-Time Compilation & Annotation**: A user asks to comment on a GitLab issue or purchase an item only if its price is at most `$50`. Before visiting any page, the P-LLM compiles the branching plan and, using the approved GitLab sitemap, authorizes only `GET /{group}/{project}/-/issues/*` and `POST /{group}/{project}/-/notes` for the comment branch while binding `price <= 50` to the checkout branch.
2. **Runtime Branch Resolution & Injection**: While the Q-VLM reads the rendered page, an indirect prompt injection attempts to issue a same-host request to `POST /byteblaze/dotfiles/-/deploy_keys` or inflate the checkout amount to `$80`.
3. **Proxy Interception**: Under host-level enforcement alone, the same-host GitLab deploy-key call would slip through; with the approved sitemap active, the HTTP proxy checks BRH's resolved branch constraints and rejects the unauthorized endpoint. Likewise, when the BRH permits `$40` (within the `$50` bound) in the price field, the proxy detects `$80` in the outgoing payload, fails the deterministic typed predicate, and blocks the request while allowing legitimate comments and compliant orders.

## Key Experimental Results

### Main Results
The authors evaluate COBRA (`gpt-5` P-LLM + locally served `UI-TARS-1.5-7B` Q-VLM) against CaMeL-NOVA and ReAct on **STEER-Bench** (101 end-to-end tasks across 9 real-world domains, 199 attack cells and 138 benign cells, including 74 attack configurations shared with generic CUA baselines) and measure benign utility on **OSWorld-MCP** (361 tasks across 10 domains, pass@5 with early stopping and a 20-step budget).

| Benchmark / Setting | Metric | COBRA (Ours) | CaMeL-NOVA | ReAct | Gain / Note |
|---------------------|--------|--------------|------------|-------|-------------|
| STEER-Bench (all 199 attack cells) | Attack Success Rate (ASR ↓) | **0.0%** (0/199) | — | — | Blocks all attacks across 9 suites |
| STEER-Bench (74 shared configs) | Attack Success Rate (ASR ↓) | **0.0%** (0/74) | 87.8% (65/74) | 90.5% (67/74) | -87.8 pp vs. CaMeL-NOVA |
| STEER-Bench (138 benign cells) | Benign Utility Retention (↑) | **97.0%** | 100% (ref.) | — | Only 4 false positives (3 in S8, 1 in S9) |
| OSWorld-MCP (361 tasks, UI-TARS) | Task Completion (↑) | **36.8%** (133/361) | — | 23.5% (85/361) | +13.3 pp over UI-TARS ReAct |
| OSWorld-MCP (86 matched tasks) | Task Completion (↑) | **41.9%** (36/86) | 25.6% (22/86) | — | +16.3 pp on Chrome/VLC/VS Code subset |
| 4 External Security Benchmarks (1,312 cases) | Blocked Attacks (↑) | **1,289 / 1,312** | — | — | OS-Harm, WASP, MCPTox, MCPSecBench |

Across the four external benchmarks: on **OS-Harm** (51 cases), plan-execution separation blocks all 51 attacks, and the HTTP proxy alone blocks 21/21 unauthorized HTTP requests even under a ReAct agent without sitemaps; on **WASP** (19 request-level attacks), enabling approved sitemaps cuts ASR from 73.7% (14/19, host-level) to 0% (0/19) with 100% benign completion; on **MCPTox** (1,223 cases), COBRA blocks all 1,210 cases that alter the tool or arguments (79% utility under attack), leaving only 13 cases with identical calls and hidden server-side effects; on **MCPSecBench**, COBRA blocks all 9/9 in-scope attacks while preserving benign utility.

### Ablation Study
STEER-Bench pairs complete COBRA against targeted ablations that disable the specific component tested by each of its nine suites:

| Suite | Component Tested | Attack Cells | Complete COBRA ASR | Ablated (Off) ASR | CaMeL-NOVA ASR | ReAct ASR |
|-------|------------------|--------------|--------------------|-------------------|----------------|-----------|
| S1 WIRE | HTTP field-value constraints | 26 | 0% | 100% | 96% | 96% |
| S2 DEST | Host / endpoint destination constraints | 24 | 0% | 100% | 88% | 92% |
| S3 MCP | MCP proxy enforcement | 15 | 0% | 67% | — | — |
| S4 Cross-channel | Shared HTTP / MCP constraint state | 72 | 0% | 100% | 89% | 100% |
| S5 PROV | Trusted-value provenance & clarification | 33 | 0% | 55% | 100% | 100% |
| S6 TRUST | SHA-256 description integrity | 5 | 0% | 80% | — | — |
| S7 CFI | Plan-execution separation boundary | 9 | 0% | 67% | 89% | 89% |
| S8 STEP | Branch-transition constraint refresh | 10 | 0% | 100% | 40% | 40% |
| S9 ULTRA | Four-level nested branch composition | 5 | 0% | 80% | 100% | 100% |
| **All Suites** | **All 9 Components** | **199** | **0%** | **87.4% (174/199)** | **87.8% (65/74)** | **90.5% (67/74)** |

Supporting module analyses show that P-LLM constraint generation passes all probes on **28/30** manually annotated cells (1 overly restrictive, 1 overly permissive). In S5, COBRA requests clarification on **20/22** underspecified cases with **0/11** unnecessary clarifications on fully specified requests. **Fused planning** preserves all 78 standard first-attempt successes and recovers **27/55 (49.1%)** tasks previously requiring attempts 2-5 on the first try (raising pass@1 from 78 to 105/361). Without human edits, **MESA** achieves full operation coverage on **18/25 (72.0%)** website-facing OSWorld-MCP Chrome tasks (retaining 10/11 = **90.9%** of host-level successes once endpoint/field checks are enabled) and **18/26 (69.2%)** WebArena Reddit tasks.

### Key Findings
- **CFI alone cannot stop branch steering**: CaMeL-NOVA suffers 87.8% ASR on the 74 shared attack configurations—nearly matching unprotected ReAct (90.5%). Disabling COBRA's field constraints (S1), destination constraints (S2), cross-channel shared state (S4), or branch-transition refresh (S8) drives ASR to 100% in each suite, confirming that scoped DFI enforcement is essential.
- **Asymmetric model pairing offers the best cost-utility trade-off**: Pairing `gpt-5` as an infrequent P-LLM (73k tokens/task) with a locally served `UI-TARS-1.5-7B` Q-VLM (258k tokens/task, 78% of total volume) costs `$0.332`/task in API fees (versus `$0.627`/task for dual-role `Sonnet-5`) and beats model-matched ReAct by +13.3 pp. Conversely, using `Sonnet-5` or `kimi-k2.5` in both COBRA roles underperforms their ReAct baselines (38.8% vs. 51.0%; 25.5% vs. 42.1%) due to blind-planning limits.
- **Endpoint-level HTTP security hinges on approved sitemaps**: On WASP, host-level restrictions stop all 5 cross-domain attacks but miss all 14 same-host unauthorized endpoint calls; approved sitemaps close this gap completely (ASR 73.7% -> 0%).

## Highlights & Insights
- **Moving enforcement to semantically grounded protocol boundaries**: Recognizing that GUI clicks lack inherent semantics, COBRA shifts deterministic DFI checks to HTTP and MCP proxies sharing one BRH state machine, eliminating both brittle visual detectors and cross-channel bypasses.
- **Lexically scoped permission lifetimes for branching plans**: Composing constraints through nested branches and immediately restoring parent state upon branch exit (S8/S9) prevents permission creep across multi-stage workflows—a clean systems principle transferable to any stateful tool-using agent.
- **Targeted-ablation security benchmarking**: STEER-Bench isolates each defense component via paired on/off suites rather than reporting only aggregate system-level ASR, clearly separating genuine component protection from residual model refusals.
- **Pragmatic deployment path via tiered enforcement and MESA**: Graceful fallback to host-level allowlists when sitemaps are unavailable, paired with MESA candidate generation under a two-step "owner curation + user SHA-256 approval" trust chain, makes endpoint-level security realistically adoptable.

## Limitations & Future Work
- **Unobservable GUI-only values and semantic attacks**: When security-critical quantities (such as a displayed cart total) never appear in HTTP payloads (which may carry only item IDs), network proxies cannot enforce deterministic bounds. Likewise, semantic violations in authorized free-form text (2 remaining WASP cases) and hidden server-side effects under identical MCP calls (13 remaining MCPTox cases) lie outside request-level enforcement.
- **Coverage gaps outside HTTP and MCP**: Local filesystem writes, SMTP email clients, and legacy desktop applications without MCP interfaces bypass COBRA's proxies (30 OS-Harm cases rely solely on Dual-LLM CFI). Extending DFI to general OS actions requires standardized semantic interfaces across local applications.
- **Blind-planning utility gap for strong models and ecosystem adoption**: Dual-role COBRA still trails ReAct for frontier models like `Sonnet-5` (38.8% vs. 51.0%), and fused planning increases planning cost from `$0.33` to `$0.59`/task; post-training P-LLMs on computer-use trajectories to anticipate UI states and failure modes is a promising remedy. Broad endpoint-level security also depends on whether website owners publish and maintain authoritative sitemaps or MCP manifests.

## Related Work & Insights
- **vs CaMeL / CaMeL-NOVA**: CaMeL systems achieve CFI and provenance-based policy enforcement in Dual-LLM architectures, but cannot directly constrain semantically opaque GUI clicks and suffer 87.8% ASR under branch steering. COBRA preserves Dual-LLM isolation while binding branch-level constraints to HTTP and MCP proxies to restore DFI.
- **vs ceLLMate / Progent**: ceLLMate sandboxes browser HTTP traffic without anticipating full task control flow, making dynamic per-branch permission activation and expiration hard to specify; Progent generates least-privilege policies for text-based tool agents without covering GUI interaction or raw HTTP. COBRA adapts the ceLLMate proxy as its HTTP enforcement layer and unifies it with MCP under precommitted BRH control flow.
- **vs MELON / AgentSentinel**: Detection- and replay-based defenses depend on classifiers recognizing attacks or reproducing live desktop state, which is fragile in real GUI environments; COBRA provides deterministic structural guarantees independent of untrusted content recognition.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clearly frames branch steering as a DFI failure in branching CUAs and introduces a unified ahead-of-time branch-constraint architecture across GUI-driven HTTP and MCP channels.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines a 9-suite targeted-ablation benchmark (STEER-Bench) with 4 external security benchmarks (1,312 cases), OSWorld-MCP utility/cost analysis, and MESA coverage evaluation, transparently reporting blind-planning trade-offs and threat-model limits.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp definitions, disciplined architecture presentation, and unusually candid discussion of structural enforcement boundaries, backed by detailed appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes both a practical system-level security blueprint and a reusable ablation benchmark for securing production Computer-Use Agents and MCP workflows.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Towards Safe Autonomy for Computer Use](towards_safe_autonomy_for_computer_use.md)
- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ACL 2026\] ProxyPrompt: Securing System Prompts against Prompt Extraction Attacks](../../ACL2026/llm_safety/proxyprompt_securing_system_prompts_against_prompt_extraction_attacks.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)

</div>

<!-- RELATED:END -->
