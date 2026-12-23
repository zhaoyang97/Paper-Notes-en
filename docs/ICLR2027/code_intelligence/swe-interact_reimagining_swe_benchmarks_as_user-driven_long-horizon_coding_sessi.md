---
title: >-
  [Paper Note] SWE-Interact: Reimagining SWE Benchmarks as User-Driven Long-Horizon Coding Sessions
description: >-
  [ICLR 2027][Code Intelligence][Coding Agents] SWE-Interact converts 75 frontier SWE tasks into multi-turn, user-driven sessions with an agentic persona-conditioned user simulator, cutting top coding agents' resolve rates roughly in half from ~50% to ~25%.
tags:
  - ICLR 2027
  - Code Intelligence
  - Software Engineering Benchmark
  - Coding Agents
  - Multi-Turn Interaction
date: 2026-12-19
content_hash: 56277ad6d750faa9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/) for clean math rendering, diagrams, and cross-venue search.

# SWE-Interact: Reimagining SWE Benchmarks as User-Driven Long-Horizon Coding Sessions

**Conference**: ICLR 2027  
**arXiv**: [2606.30573](https://arxiv.org/abs/2606.30573)  
**Code**: [https://github.com/scaleapi/SWE-Interact](https://github.com/scaleapi/SWE-Interact)  
**Area**: Code Intelligence  
**Keywords**: Software Engineering Benchmark, Coding Agents, Multi-Turn Interaction, User Simulator, Long-Horizon Coding  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/](https://en.papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/)  

## TL;DR
SWE-Interact reframes 75 frontier single-turn SWE benchmark tasks as multi-turn, user-driven coding sessions led by a persona-conditioned, workspace-grounded user simulator, revealing that top coding agents' resolve rates drop roughly in half from ~50% to ~25% under progressive requirement disclosure.

## Background & Motivation
Frontier software engineering (SWE) benchmarks—such as SWE-bench Pro, SWE Atlas, DeepSWE, and SWE-marathon—have pushed toward long-horizon autonomous coding, evaluating whether agents can work independently for hours on complex, expanded-scope specifications. Yet this paradigm assumes that every requirement and interface detail is laid out completely upfront. Large-scale studies of real coding-agent sessions (SWE-chat) reveal a very different reality: developers typically open with terse, vague, or incomplete instructions, and only surface precise constraints, API expectations, and revisions after inspecting the agent's plans and code changes—forming an iterative goal-discovery, planning, approval, implementation, revision, and submission loop.

Existing user-in-the-loop SWE benchmarks (such as Ambig-SWE, HiL-bench, and LHAW) still begin with relatively well-specified prompts that leave localized gaps to clarify, and rely on static LLM user calls that cannot inspect the repository or run commands like a real engineer. Meanwhile, deterministic multi-round benchmarks (such as SlopCodeBench and CodeClash) script turns independently of agent behavior, stripping away the ambiguity and messiness of genuine developer collaboration. Building a realistic interactive SWE testbed has remained difficult because it requires both faithful modeling of real developer communication habits and deep workspace grounding without compromising objective evaluation.

Leveraging empirical user-behavior data from SWE-chat alongside containerized sandbox infrastructure (Harbor on Modal), SWE-Interact bridges this gap without sacrificing verifiable grading. **Core idea: preserve the repositories and original objective verifiers of frontier single-turn SWE benchmarks, and pair them with a real-data-grounded, verifier-blind agentic user simulator equipped with read-only workspace shell tools, turning one-shot implementation tasks into realistic multi-turn sessions that isolate interactive goal discovery and iterative refinement.**

## Method

### Overall Architecture
SWE-Interact adapts 75 tasks—25 manually curated from each of SWE-bench Pro, SWE Atlas (Refactoring), and DeepSWE—retaining each task's original Docker environment, codebase, and unit-test/rubric verifier while converting execution into a multi-turn Harbor session. At the start of a trial, the coding agent receives only a brief, vague overview and communicates with an isolated user simulator via an MCP-hosted `ask_user` tool, committing its initial plan and each subsequent revision. Holding the full task specification and a realistic developer persona, the user simulator inspects the agent's workspace through read-only shell commands, progressively reveals layered requirements and API critiques across turns, and hands off the final submission to the original verifier alongside a multi-dimensional trajectory diagnostic suite.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["75 Single-Turn SWE Tasks<br/>Repo + Full Spec + Original Verifier"] --> B["Real-World Persona & Progressive Disclosure<br/>Expert Nitpicker + Vibecoding"]
    B --> C["Dual-Container Sandbox & User Harness<br/>Agent ask_user ↔ User git/grep/sed/find"]
    C -->|Targeted Critique & New Constraints| D["Checkpoint Delivery & Verifier-Blind Protocol<br/>PLAN.md + Turn Commits → Original Verifier"]
    D -->|Requirements Remaining| C
    D -->|Full Goal Handed Off| E["Multi-Dimensional Trajectory Diagnostics<br/>Goal Discovery + Failure Audit + Code Evolution"]
```

### Key Designs

**1. Real-World Persona & Progressive Disclosure: replacing overly cooperative Q&A bots with a realistic senior developer**

Prior simulated users often dump the full specification at the first prompt or act overly accommodating, inflating agent scores. SWE-Interact treats persona design as a first-class benchmark component grounded in thousands of real user turns from SWE-chat. It models the most prevalent real-world pairing: the **vibecoding** interaction mode (where agents write over 99% of the code while the user does not manually edit files) and the **Expert Nitpicker** persona (senior engineers whose messages are brief, casual, direct, and exacting).

Under this persona, the user simulator opens with a high-level, underspecified request and asks the agent to inspect the repo and propose a plan. Rather than revealing all specifications at once, it layers constraints one at a time across turns, scrutinizing externally visible API signatures, edge cases, and naming conventions until the entire task goal has been communicated and satisfied.

**2. Dual-Container Sandbox & User Harness: elevating the user simulator into a workspace-grounded agent**

A static LLM user can only react to what the coding agent chooses to report, making it blind to subtle implementation errors or omitted details. SWE-Interact runs each task in Harbor on Modal with strict dual-container isolation: the solver container houses the codebase and runs each model's native agent scaffold (Codex CLI for OpenAI, Claude Code for Anthropic, Kimi CLI for Kimi, OpenCode for Gemini) with communication restricted to an MCP-hosted `ask_user` tool; the separate user-simulator container holds the complete task goal, persona instructions, and user toolset, preventing specification leakage.

Whenever the solver sends a message through `ask_user`, the harness forwards a snapshot of workspace changes to the user simulator and exposes a read/search shell tool (`git`, `grep`, `sed`, `find`) into the agent's workspace. This turns the simulated user into a dynamic, context-grounded reviewer capable of reading files, checking diffs, and issuing precise critiques tied to the actual codebase state.

**3. Checkpoint Delivery & Verifier-Blind Protocol: isolating interaction difficulty without simulator-approval bias**

Judging task success by whether a simulated user declares satisfaction introduces severe miscalibration and sycophancy bias. SWE-Interact enforces a **verifier-blind** protocol: the user simulator never sees the test suite and does not score the solution; it only drives requirement disclosure and review. Once the agent submits, Harbor evaluates the final repository state using the original benchmark's unit tests and rubrics. Because the underlying task, Docker image, and verifier remain identical to the single-turn baseline, the score gap cleanly isolates the difficulty of multi-turn user-driven collaboration.

In addition, the execution protocol requires the solver to commit its initial `PLAN.md`, commit every intermediate implementation revision after user feedback, and commit a final test patch. These structured checkpoints preserve the full state trajectory for downstream behavioral analysis.

**4. Multi-Dimensional Trajectory Diagnostics: separating intent discovery, technical bugs, and code churn**

Final resolve rate alone cannot reveal why an agent failed across a long interactive session. The authors introduce three complementary diagnostic lenses. First, **Goal Discovery** uses GPT 5.5 high to decompose each full task specification into atomic sub-goal rubric items, then uses Sonnet 4.6 high to score both `PLAN.md` (planned coverage) and each cumulative implementation commit (achieved coverage), tracing how intent coverage evolves from vague start to final handoff. Second, an independent **Failure-Mode Audit** uses GPT 5.5 to label 287 failed trajectories across five non-mutually-exclusive semantic categories: technical implementation bug, forgotten requirement, misinterpretation/bad assumption, regression, and missing user requirement.

Third, **Code Evolution** (Appendix A.7) quantifies revision discipline across checkpoints. Letting $c_t = a_t + d_t$ denote the number of changed lines (additions plus deletions) in revision $t$ and $f$ denote the changed lines in the final handoff diff relative to the starting repository, the paper defines:

$$\mathrm{ChurnOverhead} = \frac{\sum_{t=1}^{T} c_t - f}{f}, \qquad \mathrm{LateChangeShare} = \frac{\sum_{t=2}^{T} c_t}{\sum_{t=1}^{T} c_t}$$

Lower `ChurnOverhead` indicates less wasted rework beyond the final net patch, while lower `LateChangeShare` indicates that the agent captured more of the final design in its initial implementation rather than forcing heavy late-stage refactors during user review.

### A Worked Example
Consider the DeepSWE `kcp-go` stream-multiplexing task (`deepswe_kcp-go-multiplexed-kcp-s`). Under the baseline neutral simulator, the user hands over the complete flow-control and priority-scheduling specification in turn 1; the agent proposes a plan, gets immediate approval, commits a single implementation (`51cf58a`), and receives "Looks good, ship it."

Under SWE-Interact's Expert Nitpicker persona, the user opens vaguely ("I need a multiplexing layer added over kcp-go: basically one underlying connection/session should carry multiple independent ordered streams") and asks for a quick plan aligned with repo style. Across subsequent turns, the simulator inspects the workspace and layers exact API constraints one by one: correcting `NewMuxSession` to return an error during planning; rejecting the initial commit (`c4570b5`) because `MuxConfig` fields do not match the expected public surface (`ca60025`); trimming extra SNMP counters and restricting byte metrics to payload bytes (`6bc5422`); consolidating stream opening into a single priority-parameterized method (`90a4c32`); and finally requiring a missing peer-consistent stream ID getter on `MuxStream` (`414f8fa`). This progression closely mirrors real SWE-chat sessions where senior developers iteratively refine a SQLite schema.

## Key Experimental Results

### Main Results
All models are evaluated with high reasoning effort where applicable. Single-turn baselines are run once (75 tasks), while multi-turn results average two independent 75-task runs using Opus 4.7 and GPT 5.5 as the user simulator (150 trials per model; parentheses indicate changes relative to the single-turn baseline).

| Model | Single-Turn Resolve | Multi-Turn Resolve (Delta) | Multi-Turn 95% CI | Single → Multi Steps | Single → Multi Tokens (Non-Cache) | Single → Multi Cost |
|-------|---------------------|----------------------------|-------------------|----------------------|-----------------------------------|---------------------|
| Opus 4.8 | 50.7% | 26.7% (-24.0 pp) | [20.2, 34.3] | 56.1 → 180.9 (3.2×) | 0.17M → 0.35M (2.1×) | $5.09 → $11.80 (2.3×) |
| GPT 5.5 | 48.0% | 24.7% (-23.3 pp) | [18.5, 32.1] | 108.6 → 424.8 (3.9×) | 0.14M → 0.36M (2.6×) | $2.78 → $9.84 (3.5×) |
| Sonnet 4.6 | 21.3% | 18.8% (-2.5 pp) | [13.2, 25.7] | 53.6 → 174.6 (3.3×) | 0.15M → 0.24M (1.6×) | $2.96 → $6.10 (2.1×) |
| Gemini 3.5 Flash | 29.3% | 17.3% (-12.0 pp) | [12.1, 24.2] | 72.4 → 217.2 (3.0×) | 0.55M → 1.53M (2.8×) | $2.55 → $7.40 (2.9×) |
| Kimi K2.6 | 25.3% | 14.7% (-10.7 pp) | [9.9, 21.2] | 85.5 → 144.4 (1.7×) | 1.19M → 5.37M (4.5×) | n/a |

(Note: Table 1 reports 18.8% for Sonnet 4.6 multi-turn resolve rate, whereas Appendix Table 4 reports 28/150 = 18.7% due to rounding.)

### Ablation Study

**User Persona Ablation (Opus 4.7 user simulator: Neutral baseline vs. Expert Nitpicker)**:

| Model | Resolve (Neutral → Ours) | Avg. Steps (Neutral → Ours) | Avg. Turns (Neutral → Ours) |
|-------|--------------------------|-----------------------------|-----------------------------|
| GPT 5.5 | 29.3% → 25.3% (-4.0 pp) | 265.0 → 339.7 (+28.2%) | 3.67 → 6.99 (+90.5%) |
| Opus 4.8 | 29.3% → 22.7% (-6.7 pp) | 108.7 → 161.4 (+48.5%) | 3.60 → 6.88 (+91.1%) |
| Sonnet 4.6 | 25.3% → 20.0% (-5.3 pp) | 113.9 → 155.8 (+36.8%) | 3.97 → 7.81 (+96.7%) |
| Gemini 3.5 Flash | 17.3% → 14.7% (-2.7 pp) | 148.7 → 202.1 (+35.9%) | 3.32 → 6.47 (+94.9%) |
| Kimi K2.6 | 13.3% → 14.7% (+1.3 pp) | 164.9 → 144.8 (-12.2%) | 2.39 → 2.97 (+24.3%) |

**User Simulator Model Ablation (Opus 4.7 vs. GPT 5.5 as user simulator)**:

| Agent Model | Resolve (Opus 4.7 / GPT 5.5) | Steps (Opus 4.7 / GPT 5.5) | Interactions (Opus 4.7 / GPT 5.5) | User Tool Calls (Opus 4.7 / GPT 5.5) |
|-------------|------------------------------|----------------------------|-----------------------------------|--------------------------------------|
| Opus 4.8 | 22.7% / 30.7% | 161.40 / 200.32 | 6.88 / 11.81 | 19.45 / 90.33 |
| GPT 5.5 | 25.3% / 24.0% | 339.73 / 509.91 | 6.99 / 12.93 | 23.79 / 120.35 |
| Gemini 3.5 Flash | 14.7% / 20.0% | 202.11 / 232.21 | 6.47 / 9.92 | 18.43 / 61.25 |
| Sonnet 4.6 | 20.0% / 17.6% | 155.84 / 193.39 | 7.81 / 14.70 | 22.77 / 115.57 |
| Kimi K2.6 | 14.7% / 14.7% | 144.77 / 144.09 | 2.97 / 3.73 | 4.95 / 12.43 |

### Key Findings
- **Single-turn mastery does not transfer to interactive workflows**: The strongest models (Opus 4.8 and GPT 5.5) solve 50.7% and 48.0% of single-turn tasks but fall to 26.7% and 24.7% in SWE-Interact, while consuming 3.2×–3.9× more steps and 2.3×–3.5× higher cost. Trials average ~7 user messages, with the longest trajectory reaching 27 user messages, 332 user workspace tool calls, and over 1,000 agent steps.
- **Discovering requirements is necessary but not sufficient for correctness**: Strong models recover >80% of latent goals even in `PLAN.md` from vague openings and reach >90% goal coverage after iterative feedback (e.g., on the OpenLibrary author-import task, GPT 5.5's plan scores 96/100 vs. Gemini 3.5 Flash's 19/100). However, nearly all models dip from plan score to first implementation checkpoint, and many trajectories still fail the verifier despite >90% goal discovery.
- **Technical bugs and forgotten constraints dominate failures**: Across 287 audited failed trajectories, **technical implementation bugs** and **forgotten requirements** each account for roughly one-third of assigned semantic failure labels, followed by **misinterpretation/bad assumptions** (~14%) and **missing user requirements** (~12%, reflecting simulator false negatives). Opus 4.8 exhibits markedly lower `ChurnOverhead` and `LateChangeShare` than peers, whereas Kimi K2.6 often submits prematurely after the first correction (averaging only 2.97–3.73 turns).
- **Persona fidelity and simulator backbone strongly shape outcomes**: Switching from a neutral prompt to the Expert Nitpicker persona nearly doubles user-agent turns (+90%+) and lowers resolve rates on 4 of 5 models by 2.7–6.7 pp. Compared to Opus 4.7, GPT 5.5 follows persona instructions much more faithfully, executes 4–5× more workspace tool calls (up to 120.35 vs. 23.79 for GPT 5.5 agent), and delivers more thorough critiques that lift Opus 4.8 and Gemini 3.5 Flash resolve rates by 8.0 pp and 5.3 pp respectively.

## Highlights & Insights
- **Verifier-blind paired comparison**: Reusing the exact Docker environments and verifiers of frontier single-turn benchmarks while restricting the user simulator to requirement disclosure cleanly isolates interactive collaboration difficulty without LLM-judge sycophancy.
- **Workspace-grounded agentic user simulation**: Giving the isolated user simulator read-only shell access (`git`, `grep`, `sed`, `find`) bridges the sim-to-real gap between static Q&A simulators and real engineers who inspect diffs before critiquing.
- **Process-level trajectory diagnostics**: Combining `PLAN.md` and per-turn commit rubrics with `ChurnOverhead` and `LateChangeShare` exposes behavioral pathologies—premature submission, forgotten earlier constraints, and excessive rework—that transfer readily to other multi-turn agent benchmarks such as data science or DevOps.

## Limitations & Future Work
- **Single persona and read-only user actions**: The benchmark currently models only the `Expert Nitpicker + vibecoding` regime with read-only shell inspection, leaving out novice users, shifting priorities, and collaborative settings where the user also edits code or runs tests.
- **Simulator robustness and backbone sensitivity**: Roughly 12% of failure labels stem from `Missing user requirement` (likely benchmark false negatives), and changing the simulator model between Opus 4.7 and GPT 5.5 shifts agent resolve rates by up to 8.0 pp, underscoring sensitivity to simulator quality.
- **High evaluation cost and statistical variance**: At $6–$12 per multi-turn trial, single-turn baselines were run once and multi-turn runs cover 75 tasks × 2 simulators (yielding 95% Wilson CI widths of ~12–14 pp); specialized, lower-cost user models could improve reproducibility and scale.

## Related Work & Insights
- **vs Ambig-SWE / HiL-bench / LHAW**: These benchmarks also study underspecification and clarification in coding tasks, but begin from relatively detailed prompts and rely on static, non-agentic user calls; SWE-Interact starts from genuinely vague requests and equips the user simulator with real-data personas and workspace inspection tools.
- **vs SlopCodeBench / SWE-EVO / CodeClash**: Prior stateful multi-round coding benchmarks evaluate iterative software evolution over predetermined, agent-agnostic turn sequences; SWE-Interact makes every turn dynamically contingent on the agent's actual workspace commits.
- **vs $\tau$-bench / $\tau^2$-Bench**: The $\tau$-bench family pioneered latent-goal user simulation with final-state verification in tool-use domains; SWE-Interact brings this paradigm into complex, long-horizon software repositories while adding workspace inspection and code-evolution churn diagnostics.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Effectively reframes existing frontier SWE benchmarks into realistic, workspace-grounded multi-turn developer sessions, exposing an under-measured capability axis.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates five frontier/open-weight models across single- vs. multi-turn runs, persona ablations, simulator-model ablations, and a 287-trajectory failure audit, though the 75-task size leaves moderately wide confidence intervals.
- Writing Quality: ⭐⭐⭐⭐☆ Clear, well-structured exposition with compelling side-by-side trajectory comparisons and thorough appendices covering confidence intervals and code-evolution metrics.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical and diagnostic testbed for building coding agents that can genuinely collaborate with developers rather than only execute upfront specifications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering](../../NeurIPS2026/code_intelligence/saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s.md)
- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](../../NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](../../NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[NeurIPS 2026\] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](../../NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)
- [\[ICLR 2027\] Knowing When to Stop: The Evidence–Action Gap in Coding Agents](knowing_when_to_stop_the_evidenceaction_gap_in_coding_agents.md)

</div>

<!-- RELATED:END -->
