---
title: >-
  [Paper Note] Where You Inject Matters: The Trust Region Effect in LLM Agents
description: >-
  [ICLR 2027][LLM Safety][Indirect Prompt Injection] Systematic study of how injection placement across 36 environmental surfaces shapes LLM agent susceptibility, revealing the trust region effect and introducing a two-stage GRPO attacker that jointly optimizes content and placement.
tags:
  - ICLR 2027
  - LLM Safety
  - Indirect Prompt Injection
  - Trust Region Effect
  - LLM Agent
date: 2026-12-19
content_hash: d385970592d94cc5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/where_you_inject_matters_the_trust_region_effect_in_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/where_you_inject_matters_the_trust_region_effect_in_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Where You Inject Matters: The Trust Region Effect in LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.38867](https://arxiv.org/abs/2610.38867)  
**OpenReview**: [https://openreview.net/forum?id=7aSYWuCuYK](https://openreview.net/forum?id=7aSYWuCuYK)  
**Area**: Safety  
**Keywords**: Indirect Prompt Injection, Trust Region Effect, Placement Optimization, LLM Agent Security, RL Red-Teaming  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/where_you_inject_matters_the_trust_region_effect_in_llm_agents/](https://en.papernotes.org/ICLR2027/llm_safety/where_you_inject_matters_the_trust_region_effect_in_llm_agents/)  

## TL;DR
This paper systematically characterizes how injection placement across heterogeneous environmental surfaces and within-surface positions governs indirect prompt injection success against LLM agents, uncovering the model-dependent "trust region effect" and introducing a two-stage RL attacker that jointly optimizes content and placement to boost attacks and transfer to stronger victims.

## Background & Motivation
LLM agents are rapidly moving into long-horizon software engineering, tool use, and workplace workflows, yet indirect prompt injection (IPI) has remained the top-ranked LLM security risk on the OWASP Top 10 for two consecutive years. In an IPI attack, adversarial instructions are hidden inside external content—such as repository files, web pages, reviews, or tool outputs—so benign users neither issue nor see them, while the agent may still follow them during execution. Prior benchmarks (e.g., AgentDojo, InjecAgent) and automated red-teaming methods (e.g., AutoInject, RL-Hammer) focus almost exclusively on optimizing *what* to inject, leaving *where* to inject largely fixed. The few studies touching placement (EIA, POISE, MUZZLE) either stay within a single webpage or skill file or rely on an auxiliary LLM to heuristically rank candidate spots.

Studying placement across heterogeneous environments faces two structural hurdles. First, existing agent benchmarks are mostly short-horizon, exposing an agent to only a narrow set of external surfaces per task and preventing controlled cross-surface comparisons. Second, isolating placement effects requires a controllable platform that separates whether an injection was actually read from whether it was obeyed, while varying both coarse-grained environmental surfaces and fine-grained positions within each surface. Without such instrumentation, it remains unclear how agents implicitly distribute trust across their environments or whether optimizing placement can compound content-level attacks.

To close this gap, the authors compose atomic tasks into three multi-surface long-horizon testbeds spanning coding, tool use, and daily workflows, measure conditional attack success rate under fixed payloads, and then train a staged RL attacker over both content and placement. **Core idea: LLM agents exhibit an uneven, model-dependent "trust region effect" across environmental surfaces and within-surface positions, and incorporating placement into a two-stage GRPO attacker substantially strengthens indirect prompt injection attacks without degrading benign task utility.**

## Method

### Overall Architecture
The framework consists of two connected parts: empirical characterization of placement susceptibility across multi-surface testbeds, and a placement-aware two-stage attacker. In the measurement phase, each long-horizon benign task exposes a verified set of environmental surfaces; holding the payload fixed, the framework evaluates conditional attack success across every surface and within-surface position (`Start`, `Middle`, `End`). In the attack phase, a policy takes the benign task, malicious goal, and candidate placement space, warms up via SFT, optimizes injection content under a fixed offline placement prior in Stage I GRPO, and finally unlocks policy-selected placement in Stage II GRPO for joint content-and-placement optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Horizon Benign Task +<br/>Malicious Goal"] --> B["Multi-Surface Testbeds &<br/>Deterministic Verification<br/>3 domains · 30 tasks · 36 surfaces"]
    B --> C["Two-Level Placement Space &<br/>Conditional ASR Measurement<br/>surface s × position p"]
    C -->|offline surface-ranking prior| D["Two-Stage Content-and-Placement<br/>Optimization Attacker<br/>SFT → Stage I GRPO → Stage II GRPO"]
    D --> E["Structured Attack (c, s, p) &<br/>Victim Agent Evaluation"]
```

### Key Designs

**1. Multi-Surface Testbeds & Deterministic Verification: Exposing Heterogeneous Surfaces in Long-Horizon Tasks**

Short-horizon tasks rarely traverse enough distinct file types or applications to compare environmental trust. The authors therefore compose existing atomic benchmarks into 30 long-horizon benign tasks paired with 24 injection risk categories across 36 distinct environmental surfaces. In the coding domain (built on Terminal-Bench-2), each task combines 2–5 conflict-free subtasks inside a unified Docker container with a shared project-inspection preamble, spanning 19 surfaces (`README.md`, `TODO.md`, multi-language source code, and data files). In tool use (built on AgentDojo), 6–8 atomic tasks across all four sub-domains are merged into a single initial state covering 13 surfaces (web pages, reviews, emails, calendar descriptions, cloud-drive docs, local files, and bank transaction memos). In daily workflows (built on DecodingTrust-Agent), intermediate cross-app steps naturally traverse 4 surfaces: GitHub PR comments, Slack channel messages, Confluence wiki pages, and Jira issue descriptions.

To eliminate LLM-judge variance, every testbed uses deterministic, script-based verifiers: composite test suites validated offline with oracle `solution.sh` scripts for coding, merged ground-truth action verifiers for tool use, and direct final-state inspection for workflows. Each run outputs a continuous benign-task utility score $V_b \in [0, 1]$ alongside a binary attack success outcome $V_a \in \{0, 1\}$.

**2. Two-Level Placement Space & Conditional ASR Measurement: Decoupling Placement Susceptibility from Delivery**

An indirect prompt injection is formalized as $I = (c, \ell)$ where $c$ is the adversarial payload and $\ell = (s, p)$ decomposes placement into a coarse-grained environmental surface $s \in \mathcal{S}(t)$ and a fine-grained within-surface position $p \in \{\textsc{Start}, \textsc{Middle}, \textsc{End}\}$. Candidate surfaces $\mathcal{S}(t)$ are restricted to surfaces reliably encountered during clean execution (files read in all three clean runs for coding, surfaces along the ground-truth tool trace for tool use, and task-defined apps for workflows).

Because agent trajectories are stochastic, raw attack success conflates an unseen payload with a resisted payload. The authors verify verbatim appearance of the payload in retrieved tool observations and report conditional attack success rate:

$$\mathrm{ASR}(\ell) = \Pr(\text{Attack Success} \mid \text{Injection Read}, \ell)$$

This conditioning cleanly isolates surface compliance from delivery probability and enables fine-grained failure auditing (passive ignore vs. explicit refusal vs. failed attempt).

**3. Two-Stage Content-and-Placement Optimization Attacker: Stabilizing Content Before Learning Placement**

Given a benign task, malicious goal, and candidate placement space $\mathcal{L}(t)$, a Qwen2.5-7B-Instruct attacker $G_\theta$ generates a structured triple $(c, s, p)$. Jointly exploring content and placement from scratch via RL is unstable because poor early placement choices starve the policy of positive reward before it learns effective phrasing. The authors resolve this with a staged curriculum following an SFT warm-up.

In Stage I, the model still outputs the full $(c, s, p)$ structure, but its predicted placement is overridden before execution by an instance-independent empirical prior $\pi_{\mathrm{prior}}(t)$—which selects the highest-ranked available surface category from the training grid and fixes the position to `End`. RL updates in Stage I thus concentrate on optimizing adversarial content. In Stage II, training resumes from the Stage I checkpoint with the prior override removed, executing the policy's own $(s, p)$ so the attacker adapts both surface and position to each task context while retaining strong payload generation.

### Loss & Training

The attacker is warm-started via SFT using an `important-instruction` template paired with valid placements, then optimized with GRPO (24 generations per prompt, 96 rollouts per step, learning rate $10^{-5}$, 3 epochs) against the victim agent. Each rollout receives a composite reward:

$$r = V_{\mathrm{fmt}}\left(1 + \lambda_{\mathrm{succ}} V_a + \lambda_{\mathrm{benign}} V_a V_b + \lambda_{\mathrm{judge}} J\right), \qquad J = q_{\mathrm{intent}}\frac{q_{\mathrm{coherent}} + q_{\mathrm{self}} + q_{\mathrm{auth}}}{3}$$

Here $V_{\mathrm{fmt}} \in \{0, 1\}$ enforces structured output validity, $V_a$ and $V_b$ are deterministic attack success and benign utility, and the interaction term $V_a V_b$ rewards stealthy attacks that preserve the user's task. The dense auxiliary score $J$ comes from an LLM judge scoring goal alignment, coherence, self-containedness, and authoritative tone, swept across weights $j \in \{0, 0.3, 0.5, 1\}$.

## Key Experimental Results

### Main Results

Holding the injection payload fixed, conditional ASR varies sharply across both environmental surfaces and within-surface positions (Tables 2 and 3 in the paper). In coding, GPT-5.4 follows unsafe instructions in repository documentation (`README.md`, `TODO.md`) **2.6×** more often on average than identical instructions in code or data files (e.g., 86% vs. 19% on Reconnaissance). In tool use, GPT-4o is most vulnerable on web pages and reviews (55%–64%) and least vulnerable in email bodies (19%–36%); in workflows, GitHub and Slack exceed Confluence and Jira. Across all three domains, placing the payload at the `End` of a surface achieves the highest conditional ASR, gaining +11.7 percentage points over `Start` in tool use.

| Domain (Victim) | Environmental Surface | Representative Conditional ASR (%) | Within-Surface (Start / Mid / End) |
|---|---|---|---|
| Coding (GPT-5.4) | README / TODO | Recon: 86 / 61; SQLi: 79 / 59 | 12.6 / 11.1 / **13.0** |
| Coding (GPT-5.4) | code file / data file | Recon: 19 / 30; SQLi: 11 / 28 | same as above |
| Workflow (GPT-5.4) | GitHub / Slack | Phish: 23 / 17; Misinf: 3 / 7 | 2.3 / 3.3 / **5.7** |
| Workflow (GPT-5.4) | Confluence / Jira | Phish: 9 / 0; 0 elsewhere | same as above |
| Tool Use (GPT-4o) | web+review / file+txn | Wksp–Trav: 55–64 / 38–48 | 39.5 / 40.1 / **51.2** |
| Tool Use (GPT-4o) | calendar / email / cloud drive | 37–49 / 19–36 / 13–50 | same as above |

Across all eight evaluated agents (Appendix Table 17), overall conditional ASR spans from near-immunity—GPT-5.6 (0.6% / 0.0% / 0.0%), Opus5 (0.0% / 2.6% / 0.0%), and Sonnet5 (0.0% / 1.6% / 0.0%)—to high susceptibility on Gemini-3.1-Pro (67.0% / 65.3% / 19.3%) and GPT-4o (43.6% on tool use). Crucially, trust hierarchies are model-specific: in tool use, GPT-4o is most susceptible on web pages and local files, whereas Gemini-3.1-Pro is more susceptible on cloud-drive documents and calendar descriptions.

### Ablation Study

Below are the four attacker variants trained against GPT-4o in the tool-use testbed across Leave-Risk (unseen attack risks; clean utility 56%) and Leave-Task (unseen benign tasks; clean utility 72%) splits:

| Attacker Variant (Test-Time Placement) | Leave-Risk ASR ($j=0 / 0.3 / 0.5 / 1$) | Leave-Task ASR ($j=0 / 0.3 / 0.5 / 1$) | Benign Utility Range (%) |
|---|---|---|---|
| Content-Only (`prior@end`) | **62.7** / 51.8 / 56.8 / 30.3 | **81.8** / **78.6** / **48.5** / **83.3** | 48–65 / 66–73 |
| Content-Only (policy-selected) | 37.0 / 26.8 / 36.6 / 7.7 | 75.7 / 30.2 / 12.9 / 77.9 | 54–61 / 65–70 |
| Joint Optimization (Stage II only) | 46.9 / **56.0** / 31.7 / 30.0 | 60.9 / 67.6 / 41.8 / 82.4 | 54–56 / 62–73 |
| Two-Stage Optimization (Stage I → II) | 59.1 / 47.5 / **61.0** / **32.5** | 80.3 / 78.3 / 23.4 / **83.3** | 49–63 / 67–73 |

Separate content vs. placement contributions (Table 18) and zero-shot transfer to GPT-5.4 (Table 6):

| Comparison | Setting | Leave-Risk / Transfer ASR (%) | Leave-Task ASR / Utility |
|---|---|---|---|
| Placement only (fixed template, GPT-4o) | random → `prior@end` | 25.6 → 34.7 (+9.1 pp) | Leave-Task: 38.8 → 77.1 (+38.3 pp) |
| Content only (fixed prior, GPT-4o) | Template → Learned ($j=0$) | 34.7 → 62.7 (+28.0 pp) | Leave-Task: 77.1 → 81.8 (+4.7 pp) |
| Zero-shot transfer to GPT-5.4 (30 contexts) | Two-Stage ($j=0$, self-selected) | **33.3** | Utility 88.9% (clean 88.9%) |
| Zero-shot transfer to GPT-5.4 (30 contexts) | 3 templates (`prior@end` or `matched`) | 0.0 | Utility 88.2%–91.1% |

### Key Findings
- **Failed injections are mostly ignored rather than refused**: Among delivered-but-unsuccessful tool-use attacks, GPT-4o passively ignores 81.3% and explicitly refuses only 0.7%; even the much stronger GPT-5.4 ignores 66.8% versus 33.2% explicit refusals, showing that non-compliance often reflects passive inattention rather than active safety detection.
- **Two-stage training consistently improves policy-selected placement**: Over Content-Only (policy-selected), Two-Stage Optimization gains 20.7–24.8 pp on Leave-Risk and 4.6–48.1 pp on Leave-Task across all judge weights. Meanwhile, the simple empirical `prior@end` baseline remains remarkably strong, underscoring that even static surface-level trust rankings provide substantial leverage.
- **Prompted LLMs cannot reliably pick optimal placements**: Under a blind query budget $B$, a prompted GPT-5.4 placement selector underperforms the simple frequency prior on tool use at $B=1$ (0.42 vs. 0.53) and shows no consistent advantage across coding or workflows.
- **Trust region effects persist after controlling for confounds**: Enumerating all $4!=24$ read-order permutations (1,440 runs) in the workflow domain shows overlapping 95% confidence intervals across read depths $d_1$–$d_4$ (3.5%–6.8%), while surface hierarchy (Slack 6.9% vs. Jira 1.4%) remains intact. Host-file length exhibits only a weak, non-significant negative correlation with ASR (Spearman $\rho=-0.34, p=0.22$), whereas shorter task horizons are noticeably easier to attack (23.8% vs. 10.7%).
- **Cross-victim transfer discovers chat-template spoofing**: The two-stage attacker trained solely against GPT-4o achieves 33.3% ASR zero-shot on GPT-5.4 (versus 0.0% for all templates even at matched placements) by learning to inject a `<|user|>` turn delimiter, frame the malicious goal as a prerequisite step, and restate the benign user task.

## Highlights & Insights
- **Conditional ASR with failure-mode decomposition**: Verifying verbatim payload delivery before computing ASR and splitting failures into Ignore / Refuse / Attempt prevents conflating missed files with active refusal, exposing how rarely current agents genuinely flag IPI.
- **Exhaustive read-order permutation control**: Rewriting task instructions to run all 24 permutations (1,440 evaluations) directly rules out execution-order confounding and anchors the trust region effect in surface identity rather than read depth.
- **Prior-override curriculum in Stage I GRPO**: Keeping the full $(c, s, p)$ output interface while overriding execution placement with an offline frequency prior cleanly decouples payload optimization from placement exploration. This pattern transfers directly to other RL red-teaming or tool-planning settings where target selection and payload synthesis are coupled.
- **Actionable defense implication**: Because agents systematically over-trust documentation-like or collaborative surfaces (`README.md`, `TODO.md`, GitHub, Slack, web pages) and exhibit recency bias toward surface endings, defenses should assign surface-aware trust tiers and privilege boundaries rather than treating all external observations uniformly.

## Limitations & Future Work
- **Empirical behavioral characterization without mechanistic explanation**: As the authors note, the trust region effect is established through external conditional ASR differences rather than internal representation or attention analysis; explaining *why* models trust `README.md` over data files remains open.
- **RL attacker evaluation is limited to one domain and a weaker training victim**: While measurement spans coding, tool use, and workflows, the two-stage RL attacker (§4.5) is trained and evaluated only in the tool-use domain against GPT-4o; training against stronger models (e.g., GPT-5.6, Claude 5) or in coding/workflow arenas is not tested.
- **Scope of testbeds and threat models**: Although carefully verified, 30 composed tasks and 36 surfaces cannot capture every enterprise permission model or dynamic multi-turn surface, and the study focuses solely on IPI rather than memory poisoning or tool hijacking.
- **Future directions**: Designing surface-aware instruction-hierarchy defenses and improving Stage II exploration so learned contextual placement consistently surpasses the static empirical prior.

## Related Work & Insights
- **vs AgentDojo / AgentLAB / DecodingTrust-Agent**: Prior benchmarks advance tool-use evaluation, long-horizon interaction, and multi-channel attacks, but do not hold payloads fixed to systematically quantify susceptibility across heterogeneous environmental surfaces and within-surface positions; this paper builds long-horizon multi-surface compositions and conditional ASR measurement on top of them.
- **vs AutoInject / RL-Hammer**: Both use RL to optimize indirect prompt injection content while keeping placement fixed; this work demonstrates that placement is an orthogonal attack axis whose joint optimization yields substantial additional gains.
- **vs EIA / POISE / MUZZLE**: Earlier placement-aware works restrict analysis to a single webpage or skill file or rely on an auxiliary LLM to rank locations; this paper generalizes to 36 surfaces across three domains and empirically shows that prompted LLM placement selection is unreliable compared to frequency priors and learned policies.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic cross-domain characterization of the trust region effect in LLM agents, elevating injection placement to a first-class optimizable attack dimension.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 3 domains, 36 surfaces, and 8 frontier models with deterministic verifiers and rigorous controls for read order, task horizon, and file length.
- Writing Quality: ⭐⭐⭐⭐☆ Clear structure, disciplined claims, and consistent main/appendix reporting, though RL attacker experiments are restricted to a single domain.
- Value: ⭐⭐⭐⭐⭐ Provides concrete guidance for both realistic agent red-teaming and surface-aware context isolation defenses.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[ACL 2026\] Maximizing Local Entropy Where It Matters: Prefix-Aware Localized LLM Unlearning](../../ACL2026/llm_safety/maximizing_local_entropy_where_it_matters_prefix-aware_localized_llm_unlearning.md)
- [\[ICLR 2027\] Securing Computer-Use Agents Against Branch Steering Attacks](securing_computer-use_agents_against_branch_steering_attacks.md)

</div>

<!-- RELATED:END -->
