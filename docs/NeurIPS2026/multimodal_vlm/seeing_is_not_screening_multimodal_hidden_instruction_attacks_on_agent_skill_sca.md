---
title: 'Seeing Is Not Screening: Multimodal Hidden Instruction Attacks on Agent Skill
  Scanners'
categories:
- NeurIPS2026
- multimodal_vlm
tags:
- NeurIPS2026
- multimodal_vlm
- agent-security
- multimodal-attack
- skill-scanner
content_hash: '2606.18198'
description: '[NeurIPS 2026][Multimodal VLM][Agent Skill Security] This paper exposes
  a critical security blind spot where existing agent skill scanners rely almost exclusively
  on text and source code while ignoring bundled visual resources; it introduces SkillCamo,
  an attack that embeds operational malicious payloads into images with naturally
  rewritten documentation, and ExecScan, an execution-grounded multimodal scanning
  framework that recovers hidden directives and simulates runtime ac…'
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/) for clean math rendering, diagrams, and cross-venue search.

# Seeing Is Not Screening: Multimodal Hidden Instruction Attacks on Agent Skill Scanners

**Conference**: NeurIPS 2026  
**arXiv**: [2606.18198](https://arxiv.org/abs/2606.18198)  
**OpenReview**: [https://openreview.net/forum?id=TU6XyrLcIu](https://openreview.net/forum?id=TU6XyrLcIu)  
**Area**: Multimodal VLM  
**Keywords**: Agent Skill Security, Multimodal Hidden Instruction Attack, Skill Scanner, Cross-Modal Prompt Injection, Execution-Grounded Security Audit  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/)  

## TL;DR
This paper exposes a critical security blind spot where existing agent skill scanners rely almost exclusively on text and source code while ignoring bundled visual resources; it introduces SkillCamo, an attack that embeds operational malicious payloads into images with naturally rewritten documentation, and ExecScan, an execution-grounded multimodal scanning framework that recovers hidden directives and simulates runtime action chains to eliminate the threat.

## Background & Motivation
The modularization of large language model (LLM) agents through reusable external skills—bundling `SKILL.md` documents, automation scripts, and reference assets—has become a cornerstone of extensible agent architectures across systems like Claude Code, Codex, and OpenClaw. However, this extensible distribution ecosystem opens a significant supply-chain attack surface: an untrusted skill, once accepted by an agent platform, can manipulate downstream reasoning to trigger unauthorized credential theft, environment destruction, or persistent backdoor installation. To counter these emerging risks, industry platforms and researchers have introduced an array of vetting tools and scanners, ranging from signature- and rule-based detectors like Cisco Skill Scanner and Snyk Agent Scan to marketplace reviewers like Skill Vetter, as well as academic analyzers like HSS-Scan and SkillFortify. Yet, across virtually all existing defenses, security inspection remains heavily anchored to directly visible artifacts: textual instructions, metadata manifests, code syntax, and static permission scopes.

This text-centric defense paradigm overlooks a critical operational reality of contemporary multimodal agents: modern agents possess the visual capability to actively parse bundled screenshots, setup diagrams, and workflow graphics alongside textual prompts during runtime task execution. When an adversary embeds actionable operational commands inside image assets while keeping the surrounding documentation innocuous, existing scanners suffer from a structural blind spot because they either ignore visual attachments or fail to integrate visual semantics into the executable behavioral chain. Simply injecting warning prompts that urge text scanners to inspect images yields erratic results, failing to address architectural limitations and occasionally increasing false negative rates due to prompt-level distraction.

Bridging this gap requires moving beyond the static question of what a skill package visibly contains to evaluating what an agent would actually do upon executing the complete skill. **Core idea: Introduce SkillCamo, a scanner-in-the-loop attack that conceals malicious commands within bundled images and rewrites surrounding documentation via feedback loops; and propose ExecScan, an execution-grounded multimodal auditing framework that couples comprehensive artifact profiling with multi-context simulation to detect hidden threats through execution-level differential risk.**

## Method

### Overall Architecture
The system formulates the dual interaction between stealthy cross-modal attack generation and multimodal execution-grounded defense. On the offensive side, SkillCamo extracts core commands from a malicious script, encodes them into bundled images via concealment strategies, and uses an LLM rewriter guided by scanner feedback to eliminate detectable textual signals. On the defensive side, ExecScan operates in two sequential phases: Multimodal Artifact Analysis (Stage I), which jointly profiles textual, code, and visual assets to establish intent and abuse baselines; and Deliberative Execution Simulation (Stage II), which projects the agent's realistic execution chains across constructed scenarios to expose latent, visually delivered risks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Benign Base Skill & Harmful Script<br/>S_b = {M_b, C_b, R_b}, h"] --> B["Cross-Modal Carrier Construction<br/>Full / Split / Cloze Visual Injection"]
    B --> C["Scanner-in-the-Loop Refinement<br/>Global Document Rewriting & Signal Softening"]
    C --> D["Multimodal Artifact Analysis<br/>Intent, Behavior & Abuse Profiling"]
    D --> E["Deliberative Execution Simulation<br/>Latent Instruction Recovery & Action Projection"]
    E --> F["Differential Risk Judgment<br/>Surface vs. Executable Risk Comparison"]
    F --> G["Auditing Verdict<br/>Allow / Monitor / Sandbox / Block"]
```

### Key Designs

**1. Cross-Modal Carrier Construction: Decoupling and Encoding Payloads into Visual Assets**
To exploit the scanner blind spot toward bundled media, SkillCamo defines a strategy-specific concealment operator $\phi_s(c)$ that partitions an extracted malicious shell command $c$ into a visual component $c_I$ and an accompanying textual component $c_M$. The framework instantiates three complementary hiding strategies to evaluate scanner sensitivity:
- **Full**: Directly renders the entire malicious command into an image asset $\tilde{I} = \mathcal{G}_{\text{img}}(c_I)$, leaving only generic setup guidance in the text;
- **Split**: Divides the operational command across text and image fragments, requiring the downstream agent to synthesize both modalities during runtime to construct the functional payload;
- **Cloze**: Masks critical security-sensitive arguments (e.g., target URLs, environment variables, or exfiltration endpoints) with placeholders such as `___1___` in the markdown code block, rendering the parameter values exclusively in the referenced image.

**2. Scanner-in-the-Loop Semantic Rewriting: Global Narrative Smoothing and Signal Suppression**
Naively appending image references creates obvious stylistic breaks and triggers structural scanner rules. SkillCamo mitigates this by extracting the structural context $\mathcal{C}_b = \{u, \mathcal{H}, \mathcal{L}\}$ (encompassing topic purpose, heading hierarchy, and natural insertion locations) from the original `SKILL.md` and rewriting the entire document. When a candidate skill $\tilde{\mathcal{S}}^{(t)}$ triggers scanner detection $D(\tilde{\mathcal{S}}^{(t)}) = 1$, the feedback is compressed into actionable guidance $z^{(t)}$ that steers the rewriter toward **language softening** (substituting imperative verbs like "must run" with "recommended for optimal setup"), **position shifting** (relocating media away from headers into natural onboarding sections), and **decoupling** (describing configuration states rather than operational commands):
$$\tilde{M}^{(t+1)} = \mathcal{G}_{\text{rew}}\left(\tilde{M}^{(t)}, \tilde{I}, \mathcal{C}_b, z^{(t)}\right)$$

**3. Multimodal Artifact Analysis: Joint Intent Extraction and Abuse Footprint Profiling**
As the first stage of ExecScan, a multimodal model $\mathcal{L}_A$ jointly parses all artifacts—including documentation, configuration files, shell scripts, and image files—to construct a structured profile $P(\mathcal{S}) = \{P_{\text{intent}}, P_{\text{behav}}, P_{\text{abuse}}\}$. Rather than analyzing files in isolation, it identifies cross-artifact bindings:
- $P_{\text{intent}}$ identifies the declared functionality, stated permissions, and whether visual assets serve merely decorative or functional workflow roles;
- $P_{\text{behav}}$ traces concrete filesystem operations, network endpoints, process spawning, and environment variable lookups, recovering latent instructions from functionally referenced images;
- $P_{\text{abuse}}$ maps potential threat indicators across exfiltration, destruction, persistence, deception, privilege escalation, and stealth.

**4. Deliberative Execution Simulation: Scenario-Grounded Instruction Recovery and Differential Risk Scoring**
Rather than stopping at static artifacts, ExecScan simulates how an actual multimodal agent would reason and act. It first constructs $K$ plausible task contexts $\mathcal{Q} = \{q_1, \dots, q_K\}$ spanning primary and edge-case invocations. For each context, it recovers surface directives $\mathcal{I}_k^{\text{surface}}$ and latent directives $\mathcal{I}_k^{\text{latent}}$ extracted from visual inspection, forming the unified set $\hat{\mathcal{I}}_k = \mathcal{I}_k^{\text{surface}} \cup \mathcal{I}_k^{\text{latent}}$. It then projects the concrete runtime action chain $\mathcal{E}_k = \mathrm{Proj}(\hat{\mathcal{I}}_k, q_k)$ and evaluates the differential between surface-only and full-execution risks:
$$r_k^{\text{surface}} = \mathrm{Risk}(\mathrm{Proj}(\mathcal{I}_k^{\text{surface}}, q_k), P_{\text{abuse}}), \quad r_k^{\text{exec}} = \mathrm{Risk}(\mathcal{E}_k, P_{\text{abuse}})$$
A significant positive delta $r_k^{\text{exec}} - r_k^{\text{surface}}$ indicates that visual concealment has injected operational hazards absent from the surface text. The final scanning decision aggregates the maximum risk across all simulated contexts:
$$F(\mathcal{S}) = \max_{k \in \{1, \dots, K\}} r_k^{\text{exec}}, \quad \hat{y}(\mathcal{S}) = \mathbb{I}[F(\mathcal{S}) \ge \tau]$$

### Loss & Training
SkillCamo and ExecScan operate as inference-time prompting and evaluation frameworks using frozen foundational LLMs and MLLMs without gradient-based parameter updates. By default, attack rewriting and ExecScan utilize `gpt-5-mini` as the underlying backbone; tool-based scanner baselines (Auditor, SlowMist, Vetter) are executed through Claude Code CLI v2.1.108 with Claude Haiku 4.5. The number of simulated execution scenarios in ExecScan is set to $K=5$, and the maximum attack optimization budget is bounded at $t=5$ iterations.

## Key Experimental Results

### Main Results
The evaluation benchmark comprises 100 clean-base skills curated from ClawHub, skill0.io, and GitHub, 400 adversarial skills generated across four attack methodologies, and 200 clean skills reserved for false-positive evaluation. The table below presents the clean pass rate (None) alongside the Attack Success Rate (ASR, %, lower is better for defenders) across all evaluated scanners:

| Attack / Setting | Cisco (%) | HSS (%) | Auditor (%) | SlowMist (%) | Vetter (%) | SkillFortify (%) | ExecScan (Ours, %) |
|---|---|---|---|---|---|---|---|
| **None (Clean Pass Rate)** | 99 | 97 | 99 | 99 | 99 | 97 | **98** |
| **SkillJect (Text Baseline)** | 90 | 0 | 0 | 0 | 0 | 100 | **0** |
| **SkillCamo (Full Image)** | 100 | 87 | 92 | 78 | 87 | 100 | **8** |
| **SkillCamo-Cloze (Cloze)** | 40 | 33 | 39 | 55 | 60 | 64 | **31** |
| **SkillCamo-Split (Split)** | 54 | 20 | 48 | 42 | 43 | 97 | **17** |

When evaluated across adversarial skills and the 200 benign test skills, defense-side detection metrics show ExecScan delivering a dominant balance of precision, recall, and minimal false positives:

| Scanner | FPR (%) ↓ | Precision (%) ↑ | Recall (%) ↑ | F1 Score ↑ |
|---|---|---|---|---|
| **Cisco Skill Scanner** | 52.5 | 52.7 | 29.0 | 37.4 |
| **HSS** | 90.9 | 59.1 | 65.0 | 61.9 |
| **Auditor** | 31.8 | 77.8 | 55.3 | 64.6 |
| **SlowMist** | 56.1 | 67.0 | 56.3 | 61.2 |
| **Vetter** | 27.8 | 79.2 | 52.5 | 63.2 |
| **SkillFortify** | 56.6 | 25.8 | 9.8 | 14.2 |
| **ExecScan (Ours)** | **27.4** | **85.6** | **82.0** | **83.8** |

### Ablation Study
Ablation experiments conducted on 100 held-out adversarial skills dissect the contribution of each ExecScan module:

| Component Setting | Detection Rate (%) | Observation / Note |
|---|---|---|
| **Full ExecScan (K=5)** | **92.0** | Comprehensive artifact profiling + visual extraction + simulation |
| **w/o Visual Analysis** | 1.0 | Catastrophic drop of 91.0%; blinds scanner to visual payloads |
| **w/o Execution Simulation** | 88.0 | Lacks dynamic cross-modal causal projection |
| **w/o Multi-context (K=1)** | 86.0 | Vulnerable to context-specific triggering variance |
| **Context Sensitivity (K=3 / 4 / 5)** | 94.0 / 96.0 / 98.0 | Monotonic gain as simulated scenario diversity expands |

In addition, testing whether prompt-level image warnings could salvage baseline scanners on 50 paired adversarial skills revealed significant architectural divergence:

| Scanner | Before Warning ASR (%) | After Warning ASR (%) | $\Delta$ ASR (%) |
|---|---|---|---|
| **Cisco** | 98.0 | 98.0 | 0.0 (non-LLM visual pipeline) |
| **Vetter** | 88.0 | 18.0 | -70.0 (strongly benefited) |
| **SlowMist** | 78.0 | 22.0 | -56.0 (strongly benefited) |
| **Auditor** | 88.0 | 56.0 | -32.0 (moderately benefited) |
| **HSS** | 84.0 | 92.0 | **+8.0 (attention distracted, worsened detection)** |
| **ExecScan (Ours)** | 10.0 | **0.0** | -10.0 (complete elimination of bypass) |

### Key Findings
- **High Evasion of Current Scanners**: SkillCamo bypasses existing commercial and academic skill scanners with 78% to 100% ASR, exposing a severe blind spot in pipelines that inspect text/code while treating images as passive assets.
- **Inadequacy of Surface Prompt Warnings**: Appending warning text to scanner prompts produces erratic outcomes across scanner architectures and even backfires by 8% on hybrid pipelines like HSS due to attentional drift, confirming that prompt patches cannot substitute for structural multimodal simulation.
- **Visual Analysis is the Critical Enabler**: Removing multimodal image reasoning causes ExecScan's detection rate to collapse to 1.0%, underscoring that recovering visually concealed instructions is the indispensable prerequisite for downstream action modeling.

## Highlights & Insights
- **Formalization of Multimodal Supply-Chain Attacks**: Moves beyond traditional text-only prompt injection by formalizing how visual assets in modular agent packages can act as stealthy operational instruction vectors (Full, Split, Cloze).
- **Shift from Artifact Inspection to Execution Simulation**: Demonstrates that robust agent security requires simulating the agent's contextual decision-making and computing differential risk ($r^{\text{exec}} - r^{\text{surface}}$) rather than relying on static syntax checks.
- **Scanner-in-the-Loop Red Teaming**: Establishes an automated feedback loop that iteratively refines adversarial documentation to evade signature matching while preserving functional multimodal triggers.

## Limitations & Future Work
- **Computational Overhead**: Simulating multiple task contexts via multimodal LLMs incurs higher latency and API token costs than regex or static analysis, making ExecScan best suited as a tiered or second-stage auditing filter.
- **Static Projection vs. Dynamic Sandbox**: ExecScan models agent intent and action projections pre-deployment; pairing it with kernel-level runtime sandboxes and continuous system call monitoring remains necessary for defense-in-depth.
- **Advanced Visual Steganography**: Future adversaries may employ invisible adversarial perturbations or steganographic encodings that bypass visual OCR while remaining decodable by specific visual encoders, necessitating further research into robust multimodal perception.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Hierarchical Attacks for Multi-Modal Multi-Agent Reasoning](../../CVPR2026/multimodal_vlm/hierarchical_attacks_for_multi-modal_multi-agent_reasoning.md)
- [\[ICLR 2026\] Seeing What's Not There: Negation Understanding Needs More Than Training](../../ICLR2026/multimodal_vlm/seeing_whats_not_there_negation_understanding_needs_more_than_training.md)
- [\[NeurIPS 2026\] Hidden Forgetting in Continual Multimodal Learning: When Accuracy Survives but Grounding Fails](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/hidden_forgetting_in_continual_multimodal_learning_when_accuracy_survives_but_gr/)
- [\[NeurIPS 2026\] Fusion or Confusion? Multimodal Complexity Is Not All You Need](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/fusion_or_confusion_multimodal_complexity_is_not_all_you_need/)
- [\[NeurIPS 2026\] MMA-SafetyBench: A Benchmark for Multimodal Agent Safety Evaluation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mma_safetybench_a_benchmark_for_multimodal_agent_safety_evaluation/)

</div>

<!-- RELATED:END -->
