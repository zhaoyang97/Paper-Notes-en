---
content_hash: f8ce5f2918860328
description: '[NeurIPS 2026][Robotics][robot learning] Nautilus proposes a domain-specific
  agent harness for robot learning research that leverages typed interface contracts,
  chambered execution, and a uniform two-tier transport substrate to turn natural
  language prompts into reproducible, plug-and-play evaluation and deployment workflows
  across diverse policy families, benchmarks, and real robots.'
tags:
- NeurIPS 2026
- Robotics
- robot learning
- evaluation benchmarks
- agent harness
- cross-policy evaluation
- unified interfaces
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/nautilus_from_one_prompt_to_plug_and_play_robot_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/nautilus_from_one_prompt_to_plug_and_play_robot_learning/) for clean math rendering, diagrams, and cross-venue search.

<!-- English edition: Terminology standardized via glossary, reviewed for quality. -->

# Nautilus: From One Prompt to Plug-and-Play Robot Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11665](https://arxiv.org/abs/2605.11665)  
**Code**: [https://yufengjin.github.io/nautilus/](https://yufengjin.github.io/nautilus/)  
**Area**: Robotics  
**Keywords**: robot learning, evaluation benchmarks, agent harness, cross-policy evaluation, unified interfaces  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/nautilus_from_one_prompt_to_plug_and_play_robot_learning/](https://en.papernotes.org/NeurIPS2026/robotics/nautilus_from_one_prompt_to_plug_and_play_robot_learning/)  

## TL;DR
Nautilus proposes a domain-specific agent harness for robot learning research that leverages typed interface contracts, chambered execution, and a uniform two-tier transport substrate to turn natural language prompts into reproducible, plug-and-play evaluation and deployment workflows across diverse policy families, benchmarks, and real robots.

## Background & Motivation
Robot learning research is severely fragmented across three orthogonal dimensions: policy families (including imitation learning IL, vision-language-action models VLA, reinforcement learning RL, and world action models WAM), benchmark suites (such as LIBERO, RoboCasa, ManiSkill, and ALOHA), and physical robot embodiments (single-arm, bimanual, dexterous hands, legged platforms, and humanoids). Because each open-source policy implementation or benchmark suite is developed with tightly coupled software stacks, bespoke dependencies, and custom observation-action conventions, evaluating any given policy on a new benchmark or deploying it onto real hardware requires researchers to manually craft custom adapters, Docker container configurations, smoke tests, and validation procedures. Across the academic ecosystem, this pairwise integration paradigm imposes a field-scale engineering burden scaling as $\Theta(N \cdot M \cdot K)$, creating an intractable barrier to fair cross-family reproduction and standardized evaluation.

General-purpose coding agents (such as Claude Code, OpenHands, and SWE-agent) have demonstrated remarkable capabilities in classical software engineering tasks, yet they persistently fail when tasked with end-to-end robot learning workflows. This recurrent breakdown stems not from a deficit in LLM code-generation power, but from a fundamental harness deficiency. Robotics research workflows critically depend on domain-specific procedural priors, rigorous environment dependency isolation, and systematic verification milestones; without stable, structured abstractions to target, general-purpose agents repeatedly attempt to re-derive pair-specific glue code from scratch, failing to accumulate reusable engineering assets and collapsing amid multi-tier dependency conflicts.

This work addresses this challenge by shifting the unit of engineering effort from pairwise, bespoke integration to reusable, contract-driven onboarding, reducing the overall ecosystem complexity to $\Theta(N + M + K)$. **Core idea: construct the first domain-specific agent harness for robot learning that combines typed interface contracts, chambered container execution, and uniform two-tier transport as a rock-solid substrate, mediated by Guides, Sensors, and an MCP-backed contract registry to enable reliable, prompt-driven, plug-and-play policy evaluation and real-world robot deployment.**

## Method

### Overall Architecture
Nautilus operates as an agent plugin built atop commodity coding-agent harnesses, interpreting high-level user requests (e.g., "evaluate policy $\pi_0$ on the LIBERO benchmark") and dispatching them into end-to-end executable workflows. The architecture is organized into two primary layers: a foundational Substrate that enforces three engineering invariants—typed interface contracts, chambered execution environments, and uniform transport—providing an immutable, policy-agnostic interaction surface; and a Content Layer providing robotics-specific guidance. The Content Layer comprises Guides (steering actions before generation), Sensors (auditing generated code and runtime behavior), State (a persistent, machine-introspectable contract registry served via FastMCP), and Workspace Artefacts (structured logs and human-readable receipts) that jointly guarantee reliability, auditability, and cross-task reusability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["User Natural Language Prompt<br/>/nautilus:eval command"] --> B["Guides: Intent Routing & Skills<br/>Task decomposition & subagent dispatch"]
    subgraph S1 ["State Contract Registry"]
        direction TB
        C["State Spec Retrieval & Validation<br/>FastMCP read-only typed schema query"]
    end
    B --> S1
    S1 --> D["Typed Interface Contract Generation<br/>Policy / Benchmark / Robot"]
    D --> E["Chambered Execution Setup<br/>uv + Docker isolated dependency management"]
    subgraph S2 ["Uniform Transport & Sensor Gating"]
        direction TB
        F["Tier-2 Lightweight WebSocket Transport<br/>Decoupled from native ROS 2 / driver details"]
        G["Sensors: Multi-Stage Guardrails<br/>Spec comparison & tiered smoke testing ladder"]
    end
    E --> S2
    S2 --> H["End-to-End Evaluation & Real Deployment<br/>Transparent execution logs & reproduction receipts"]
```

### Key Designs

**1. Typed Interface Contracts: Standardized Abstractions for Combinatorial Decoupling**

To eliminate the brittle custom data adapters historically required between heterogeneous policies, simulators, and physical embodiments, Nautilus introduces three immutable typed interface contracts. The Policy contract specifies `infer(obs) -> actions` with an optional `reset` function; the Benchmark/Environment contract standardizes `reset(seed) -> Observation` and `step(action) -> Transition` alongside explicit task definitions, deterministic seeds, and published success criteria; and the Robot contract unifies physical hardware via four atomic primitives: `reset`, `get_observation`, `apply_action`, and `safe_stop`. By formalizing each module as a self-contained entity satisfying its respective contract spec, any newly onboarded policy or benchmark integrates once with the shared schema and immediately achieves compatibility with all existing verified modules in the registry, collapsing integration complexity from $\Theta(N \cdot M \cdot K)$ to $\Theta(N + M + K)$.

**2. Chambered Execution: Eliminating Cross-Stack Dependency Contamination**

Addressing chronic version and toolchain incompatibilities among deep learning frameworks (PyTorch, JAX), simulation engines (MuJoCo, Isaac Lab, SAPIEN), and robotics middleware (ROS 2, hardware vendor SDKs), Nautilus isolates all executing modules inside disposable containerized chambers. The build substrate pairs Docker for system-level toolchains and graphics drivers with `uv` for deterministic, single-pass Python lock-file resolution, deliberately excluding brittle Conda or global environments. Policy inference and benchmark simulators execute in mutually isolated containers communicating solely via standardized file-system layouts (e.g., the `docker/` structure and `.classification` labels), ensuring that build failures or CUDA mismatches in one module cannot escape and contaminate others during parallel multi-agent generation.

**3. Uniform Inter-Module Communication: Bridging Simulation and Hardware via Two-Tier Transport**

To maintain millisecond-level hardware control loops while exposing a clean, uniform interface to the agent, Nautilus separates inter-module communication into two distinct tiers. Tier 1 (robot-local) confines high-bandwidth, sub-millisecond exchanges to the native robot stack via ROS 2 topics, services, and shared-memory IPC, driving manufacturer control loops at 1 kHz and sensor aggregation at 50 Hz. Tier 2 (off-robot) is the sole transport layer exposed to the agent and policy containers: a lightweight WebSocket streaming standardized observation and action payloads at a 15 Hz application loop. Because simulation benchmarks and real robot hardware expose identical Tier-2 WebSocket schemas encapsulated within Gym-compatible wrappers, agent-generated policy code can be transferred from simulation rollouts to physical hardware rollouts with zero code modifications.

**4. Sensor Guardrail System and State Registry: Reliable Content-Layer Orchestration**

General-purpose coding agents frequently fail silently due to the absence of domain-specific validation practices. Nautilus establishes a comprehensive Content Layer incorporating six runtime Sensors: pre-action destructive command filtering, render-time Dockerfile auditing, interface schema verification, spec-comparison gating, a tiered smoke testing ladder, and cross-run verification. The spec-comparison gate inspects registry specs prior to heavy container builds, immediately intercepting observation-key mismatches or action-dimension discrepancies. The tiered smoke ladder progressively validates socket liveness, step execution, observation-reward finiteness, and 1-epoch training passes to localize failures. Combined with an MCP-served, read-only State registry and dual L6 workspace artefacts (append-only Process Logs for auditors and clean Receipts for users), Nautilus establishes a dependable, verifiable research loop.

### Loss & Training
While Nautilus itself acts as a modular research harness rather than an algorithmic loss formulation, it provides standardized execution workflows for two distinct training paradigms:
- **Mode A (Benchmark-Native Dataset Training)**: Uses `train-generator` to scaffold observation-action mappers and data loaders, executing an isolated 1-epoch smoke test before initiating a detached background offline IL or RL run.
- **Mode B (Cross-Ecosystem LeRobot / Hugging Face Finetuning)**: Translates open-source datasets into policy-compatible representations and generates modular training scripts supporting LoRA, backbone freezing, and full-parameter finetuning across PyTorch and JAX backbones with locked environment snapshots.

## Key Experimental Results

### Main Results
To establish benchmark trust validation and demonstrate wrapper fidelity against official publications, the authors evaluated candidate benchmark wrappers across 16 representative (method, benchmark) configurations spanning IL, VLA, and WAM policy families using released official checkpoints.

| Policy Family | Method | Benchmark | Wrapped Success Rate (%) | Published Reference (%) | Deviation $\Delta$ (%) |
|---|---|---|---|---|---|
| IL | Diffusion Policy | LIBERO | 70.2 | 72.4 | -2.2 |
| IL | Diffusion Policy | ManiSkill | 32.4 | 30.2 | +2.2 |
| IL | Diffusion Policy | RoboTwin | 26.4 | 28.0 | -1.6 |
| IL | Diffusion Policy | ALOHA | 75.8 | 77.5 | -1.7 |
| IL | ACT | RoboTwin | 30.0 | 29.7 | +0.3 |
| IL | ACT | ALOHA | 72.8 | 72.3 | +0.5 |
| VLA | $\pi_0$ | LIBERO | 93.6 | 94.2 | -0.6 |
| VLA | $\pi_0$ | RoboTwin | 42.6 | 46.4 | -3.8 |
| VLA | $\pi_{0.5}$ | LIBERO | 97.0 | 96.8 | +0.2 |
| VLA | $\pi_{0.5}$ | RoboCasa | 18.6 | 16.9 | +1.7 |
| VLA | OpenVLA | LIBERO | 78.2 | 76.5 | +1.7 |
| VLA | OpenVLA | ManiSkill | 4.0 | 4.8 | -0.8 |
| VLA | SmolVLA | LIBERO | 88.2 | 87.3 | +0.9 |
| WAM | cosmos-policy | LIBERO | 98.4 | 98.5 | -0.1 |
| WAM | cosmos-policy | RoboCasa | 66.7 | 67.1 | -0.4 |
| WAM | Motus | RoboTwin | 86.9 | 87.0 | -0.1 |

### Ablation Study
On a controlled leave-one-benchmark-out testbed where existing benchmark support was surgically removed from public policy repositories, the authors evaluated the agent's ability to reconstruct missing integrations across four configurations.

| Configuration | Wrap Success (%)<br/>(Opus / Sonnet) | Task Success (%)<br/>(Opus / Sonnet) | Agent Turns<br/>(Opus / Sonnet) | Token Usage<br/>(Opus / Sonnet) | Cost in USD<br/>(Opus / Sonnet) |
|---|---|---|---|---|---|
| Vanilla Agent | 100.0 / 98.8 | 95.4 / 93.2 | 161.9 / 158.0 | 12.2M / 12.4M | $5.10 / $5.19 |
| Full Model (Nautilus) | 100.0 / 100.0 | 98.7 / 98.0 | 152.4 / 115.5 | 13.8M / 9.5M | $6.36 / $4.76 |
| w/o typed template | 55.3 / – | 55.1 / – | 607.5 / – | 41.7M / – | $74.94 / – |
| w/o verified image | 100.0 / 100.0 | 87.6 / 79.2 | 431.2 / 287.5 | 16.2M / 9.8M | $14.80 / $9.75 |

### Key Findings
- **Typed Interface Templates Prevent Exponential Engineering Overhead**: Stripping the Tier-2 WebSocket interface template (`w/o template`) caused wrap success on Claude Opus to plunge to 55.3%, while interaction turns quadrupled to 607.5, token usage surged to 41.7M, and monetary cost skyrocketed more than tenfold to $74.94. The agent depleted its reasoning budget attempting to rediscover socket protocols and ad-hoc IPC plumbing.
- **Harness Scaffolding Yields Outsized Gains on Smaller Backbones**: When evaluated on Claude Sonnet 4.6, Nautilus improved task success over the vanilla baseline (98.0% vs. 93.2%) while simultaneously reducing agent turns by 26.9% (115.5 vs. 158.0), token consumption by 23.4% (9.5M vs. 12.4M), and dollar cost ($4.76 vs. $5.19), validating the principle that structured harness engineering provides greater leverage to resource-efficient foundation models.
- **Seamless Sim-to-Real Substrate Transfer**: Through `nautilus-collect`, the $\pi_{0.5}$ manipulation wrapper evaluated in LIBERO simulation was directly deployed onto a physical Franka Panda arm for real-world pick-and-place without altering policy-level code. Furthermore, an RL locomotion policy was identically deployed on a Unitree H1 humanoid robot, confirming the cross-embodiment portability of the four-method Robot contract.

## Highlights & Insights
- Pioneer in formulating "Agent Harness Engineering" specifically for embodied AI and robot learning, demonstrating that the critical bottleneck in autonomous robotics research is not model intelligence but the absence of typed contracts, chambered environments, and structured validation.
- Employs an elegant two-tier communication architecture: Tier-1 ROS 2 and shared memory encapsulate real-time hardware execution at 1 kHz, while Tier-2 WebSocket abstracts all interactions into a clean 15 Hz Gym-style interface, unifying simulation benchmarks and physical robots under an identical agent-visible surface.
- Formulates a rigorous cross-policy evidence protocol for benchmark verification, replacing arbitrary scalar pass/fail thresholds with transparent reference deviation tracking across multiple independent policy families.

## Limitations & Future Work
- **Workflow Scope Boundaries**: The initial release targets reproduction, cross-evaluation, dataset finetuning, and real-robot data collection and deployment; fully autonomous closed-loop research involving automated hypothesis generation, multi-seed hyperparameter sweeps, and deep literature cross-referencing remains future work.
- **API-Level Rather Than Physics-Level Unification**: Benchmark unification occurs at the Python environment and observation-action schema level; systemic simulation discrepancies arising from differing underlying physics engines (e.g., MuJoCo vs. Isaac Sim contact dynamics) remain unaligned and require explicit reporting.
- **Upstream Harness Churn**: Implemented as a plugin on top of commercial coding-agent platforms, Nautilus inevitably inherits minor fluctuations in upstream CLI toolchains and context window management conventions.

## Related Work & Insights
- **vs LeRobot / Isaac Lab / robosuite**: Conventional platforms focus on specific simulator ecosystems or curated policy libraries, requiring bespoke glue code for external integrations; Nautilus operates as a meta-harness that provides an immutable typed contract layer, enabling zero-code-modification composition across disparate third-party repositories.
- **vs Claude Code / SWE-agent / OpenHands**: General-purpose coding agents possess powerful code-writing loops but lack robotics procedural priors and environment isolation; Nautilus equips these agents with domain Guides, runtime Sensors, and an MCP contract registry to ensure safety, reproducibility, and physical plausibility.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Presents the first comprehensive, domain-specific agent harness and typed contract architecture specifically engineered for robot learning research.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive cross-policy trust validation across 4 policy families, 5 benchmark suites, 16 official reproduction targets, rigorous leave-one-out ablations, and physical validation across two distinct robot embodiments.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally rigorous conceptual framing, clean architectural abstractions, and transparent empirical presentation throughout.]
- Value: ⭐⭐⭐⭐⭐ [Directly resolves the persistent engineering nightmare of fragmented codebases in robot learning, offering immense practical utility to the embodied AI research community.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Video2Robo: 3DGS-based Synthetic Data from One Video Enables Scalable Robot Learning](../../CVPR2026/robotics/video2robo_3dgs-based_synthetic_data_from_one_video_enables_scalable_robot_learn.md)
- [\[CVPR 2025\] Think Small, Act Big: Primitive Prompt Learning for Lifelong Robot Manipulation](../../CVPR2025/robotics/think_small_act_big_primitive_prompt_learning_for_lifelong_robot_manipulation.md)
- [\[AAAI 2026\] VPN: Visual Prompt Navigation](https://en.papernotes.org/AAAI2026/robotics/vpn_visual_prompt_navigation/)
- [\[ECCV 2026\] One Demonstration Is Enough for Real-World Robotic Reinforcement Learning](https://en.papernotes.org/ECCV2026/robotics/one_demonstration_is_enough_for_real-world_robotic_reinforcement_learning/)
- [\[NeurIPS 2026\] How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning](how_to_instruct_your_robot_dense_language_annotations_power_robot_policy_learnin.md)

</div>

<!-- RELATED:END -->
