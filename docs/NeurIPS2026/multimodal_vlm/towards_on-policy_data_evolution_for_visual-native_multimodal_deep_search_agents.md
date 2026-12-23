---
title: >-
  [Paper Note] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Deep Search] Visual-native agent harness with persistent image-bank references and closed-loop on-policy data evolution boosts Qwen3-VL across 8 deep search benchmarks, surpassing Gemini-2.5 Pro.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multimodal Deep Search
  - Visual State Reuse
  - On-Policy Data Evolution
  - Reinforcement Learning
date: 2026-10-30
content_hash: 72e160641e346600
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents/) for clean math rendering, diagrams, and cross-venue search.

# Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10832](https://arxiv.org/abs/2605.10832)  
**Code**: [https://github.com/JoeYing1019/ODE](https://github.com/JoeYing1019/ODE)  
**Area**: Multimodal VLM  
**Keywords**: multimodal deep search, agent tool use, persistent visual state, on-policy data evolution, reinforcement learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents/)  

## TL;DR
This paper introduces a visual-native agent harness supporting persistent intermediate visual state reuse and an On-policy Data Evolution (ODE) closed-loop data generation framework, enabling tools to consume intermediate visual outputs while steering task synthesis with policy rollout feedback, boosting Qwen3-VL across 8 deep search benchmarks and outperforming Gemini-2.5 Pro.

## Background & Motivation
Multimodal Large Language Models (MLLMs) are progressing rapidly from static single-image question answering toward open-world multimodal deep search. When confronting complex, open-ended user inquiries, agents must iteratively chain web search, academic retrieval, fine-grained visual manipulation, and cross-modal reasoning to gather evidence and produce well-grounded answers. However, current systems are bottlenecked along two foundational axes: in interaction execution, existing tool-use harnesses treat images retrieved from search, webpage browsing, or visual transformations as transient outputs, preventing intermediate visual evidence from being consumed by subsequent tools and effectively restricting visual reasoning to the initial input image; in training data curation, existing datasets rely heavily on pre-defined, static heuristic pipelines that cannot track the target agent's evolving capability frontier, generating either trivial tasks or unverifiable trajectories that offer little optimization signal.

This disconnect exposes a central tension: deep search is inherently a multi-step visual hypothesis-testing journey that requires both the ability to zoom in, rotate, or visually search over tool-returned images and training tasks calibrated precisely to the policy's learning frontier. Static data curation recipes inevitably produce an overabundance of solved examples or unachievable trajectories, failing to provide meaningful learning gradients.

The paper addresses this by co-designing the agent's interaction workspace and its data curation mechanism: providing a visual-native workspace where every tool-generated image is assigned a globally addressable, persistent handle, while establishing a closed-loop data generator optimized via rollout diagnostics from the policy itself. **Core idea: transform intermediate visual evidence into persistent, actionable state via an image bank reference protocol, and adaptively evolve task synthesis configurations through rollout trace diagnostics under a closed loop, orchestrating high-quality SFT demonstrations and policy-calibrated RL exploration tasks.**

## Method

### Overall Architecture
The framework is structured around two mutually reinforcing pillars: the **Visual-Native Agent Harness** and **On-policy Data Evolution (ODE)**.

In the interaction workspace, the harness unifies 9 core tools (web search, image search, scholar search, webpage browsing visit, Google Lens visual search, zoom-in, rotation, flip, and Python code execution) through an **Image Bank Reference Protocol**. Every initial image and tool-returned visual output is assigned a globally addressable handle (e.g., `<image:0>`, `<image:1>`, ...) based on its entry order, enabling any subsequent tool call to consume intermediate visual evidence directly as an input and forming a chained visual workflow.

In data generation, ODE formalizes task construction as an iterative configuration optimization problem. Governed by a frozen System Config and an evolvable configuration $\mathcal{C}_t$, the forward pipeline executes seed proposal, web exploration, graph organization, and task curation to generate candidate tasks; the backward pipeline executes rollout verification in the harness with the target policy, conducts multi-dimensional rubric diagnostics, and aggregates diagnosis signals into a configuration update $\Delta_t$ to adapt generator parameters and prompts for the next round.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    subgraph S1["Stage 1: Forward Task Synthesis & Graph Organization"]
        direction TB
        A["Seed Proposal<br/>Sample & verify entity-image pairs"] --> B["Web Exploration<br/>Gather multi-source nodes via 9 tools"]
        B --> C["Graph Organization<br/>Enrich with reasoning & perception nodes"]
        C --> D["Task Curation<br/>Extract paths & rewrite to remove shortcuts"]
    end
    subgraph S2["Stage 2: Visual-Native Execution & Verification"]
        direction TB
        D --> E["Visual-Native Workspace<br/>9 tools + persistent image bank handles"]
        E --> F["Policy Rollout<br/>SFT teacher traces / RL policy exploration"]
        F --> G["Task Verification<br/>LLM-as-a-judge comparison with ground truth"]
    end
    subgraph S3["Stage 3: Trace Diagnosis & Config Evolution"]
        direction TB
        G --> H["Trace Analysis<br/>Shared task quality & mode-specific rubrics"]
        H --> I["Rubric-Guided Optimization<br/>Attribute failures to update evolvable config Ct+1"]
    end
    I -->|Adaptive feedback| A
```

### Key Designs

**1. Image Bank Reference Protocol: enabling persistent addressing and chained execution over visual evidence**

Prior multimodal agent pipelines treat text as an accumulating context but discard returned images as terminal display outputs, preventing models from cropping or visually searching over images retrieved mid-trajectory. The Image Bank Reference Protocol registers every image into a shared repository under a unique `<image:N>` handle. The task is formulated as $\mathcal{T} = (q, \mathcal{I}, a)$, with the initial visual context $\mathcal{I}$ indexed as `<image:0>`. When an agent calls `zoom_in("<image:0>", bbox)`, the cropped region is saved as `<image:1>`. In the next step, the agent directly invokes `visual_search("<image:1>")` to retrieve candidate entity names and a clearer reference image `<image:3>`, subsequently zooming into `<image:3>` to read fine-grained text. This turns tool-produced visual artifacts into persistent operational states, establishing true multi-step visual reasoning pipelines.

**2. Evidence Graph-Guided Forward Task Synthesis: multi-hop exploration to prevent shortcut leakage**

Forward generation resolves the hallucination and leakage problems that plague naive single-prompt synthetic question generation. Guided by $\mathcal{C}_t$, the pipeline advances through four stages: **Seed Proposal** samples real-world entity-image pairs across 11 topical domains and 4 capability profiles, requiring live web verification from at least two independent sources; **Web Exploration** deploys 9 tools to build an evidence network; **Graph Organization** connects multimodal evidence and explicitly generates derived reasoning nodes via Python code execution and perception nodes via visual transformations (zoom, rotate, flip); finally, **Task Curation** traces a connected reasoning subgraph and rewrites the question to mandate multi-hop evidence while stripping superficial text shortcuts.

**3. Mode-Specific Trace Analysis and Configuration Optimization: closed-loop calibration for SFT and RL**

Static synthesis cannot satisfy the distinct requirements of different training phases. ODE's backward optimization evaluates execution traces using a seven-dimension rubric with a dual-mode split: shared task dimensions (Information Complexity, Visual Dependency, Shortcut Leakage, Verifiability) and training-utility dimensions tailored to each phase. In **SFT mode**, rubrics evaluate Step Appropriateness, Tool Usage Quality, and Tool Pattern Diversity to curate compact, visually dense teacher demonstrations. In **RL mode**, rubrics assess Capability Requirement, Difficulty Match, and Learning Utility to track the agent's current pass rates. Trace failures are attributed directly to upstream generation modules (e.g., blurry images to Seed Proposal, shortcut leakage to Task Curation), adjusting parameters in $\mathcal{C}_{t+1}$ and rolling back unproductive parameter shifts when negative drift is detected.

### Loss & Training
Agent training proceeds in two sequential phases:
1. **SFT Phase**: The model is fine-tuned on 8,855 ODE-curated teacher demonstrations (generated via GPT-5.2 rollouts) using a maximum sequence length of 64k tokens, global batch size of 64, learning rate $2 \times 10^{-5}$, and 2 training epochs.
2. **RL Phase**: Initialized from the SFT checkpoint, agents are trained with Group Relative Policy Optimization (GRPO) combined with the leave-one-out advantage estimation trick on 4,000 policy-aligned tasks. Exploration is carried out asynchronously in SGLang within the visual-native harness, sampling 6 rollouts per prompt with an actor learning rate of $2 \times 10^{-6}$, clipping ratio 0.28, no KL penalty, and a binary terminal trajectory reward judged by an LLM verifier.

## Key Experimental Results

### Main Results
Evaluated across 8 challenging multimodal deep search and reasoning benchmarks (MMBC, HLE-VL, BC-VL, VDR, MMSearch, MMSearch+, SimpleVQA, FVQA), ODE significantly boosts Qwen3-VL across both 8B and 30B scales, outperforming open-source and proprietary models under standard agent setups.

| Model / Configuration | MMBC | HLE-VL | BC-VL | VDR | MMSearch | MMSearch+ | SVQA | FVQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| **Direct Reasoning** | | | | | | | | | |
| GPT-5 | 11.2 | 15.8 | 42.9 | 10.8 | 40.7 | 14.0 | 66.0 | 56.3 | 32.2 |
| Gemini-2.5 Pro | 10.3 | 19.0 | 43.1 | 8.0 | 39.8 | 14.5 | 72.7 | 60.7 | 33.5 |
| Qwen3-VL-8B | 4.0 | 6.1 | 25.1 | 2.8 | 15.2 | 3.2 | 42.7 | 28.0 | 15.9 |
| Qwen3-VL-30B | 4.5 | 5.0 | 29.6 | 3.8 | 18.7 | 3.2 | 47.0 | 34.7 | 18.3 |
| **Agent Workflow** | | | | | | | | | |
| Gemini-2.5 Pro | 13.8 | 17.3 | 42.3 | 10.0 | 55.7 | 24.9 | 74.3 | 65.0 | 37.9 |
| Qwen3-VL-8B (Agent Workflow) | 6.2 | 5.0 | 24.3 | 5.0 | 48.7 | 9.0 | 51.3 | 45.3 | 24.4 |
| Qwen3-VL-30B (Agent Workflow) | 6.2 | 4.4 | 29.3 | 4.4 | 49.3 | 6.8 | 53.0 | 45.3 | 24.8 |
| **Multimodal Deep Search Agent** | | | | | | | | | |
| MMSearch-R1-7B | - | - | - | - | 53.8 | - | 57.4 | 58.4 | - |
| WebWatcher-32B | - | 13.6 | 26.7 | - | 55.3 | - | 59.0 | - | - |
| **Ours: Visual-Native Harness** | | | | | | | | | |
| Qwen3-VL-8B (Zero-shot Harness) | 7.6 | 6.1 | 26.1 | 4.2 | 47.3 | 10.0 | 53.0 | 44.7 | 24.9 |
| + ODE-SFT | 8.5 | 8.2 | 39.6 | 19.2 | 61.7 | 21.3 | 68.3 | 62.0 | 36.1 |
| + ODE-RL (full model) | **12.5** | **11.4** | **41.9** | **20.4** | **66.0** | **24.9** | **70.3** | **64.7** | **39.0** (+14.1) |
| Qwen3-VL-30B (Zero-shot Harness) | 7.1 | 8.5 | 32.8 | 11.0 | 57.0 | 10.0 | 63.7 | 54.3 | 30.6 |
| + ODE-SFT | 10.3 | 9.9 | 43.1 | 24.0 | 65.7 | 26.7 | 70.3 | 66.3 | 39.5 |
| + ODE-RL (full model) | **11.2** | **10.5** | **46.1** | **26.4** | **69.7** | **28.1** | **71.0** | **69.3** | **41.5** (+10.9) |

### Ablation Study
The ablations evaluate two core designs: (1) whether to maintain persistent, addressable image-bank references in the harness; (2) ODE closed-loop evolution vs. static synthesis recipes with fixed initial configurations.

| Configuration / Condition | Key Metrics (8B Model) | Note |
|---|---|---|
| **Harness Image Reference Protocol** | | |
| Full Visual-Native Harness | MMBC 12.5% / HLE-VL 11.4% / MMSearch+ 24.9% | Allows intermediate image handles to be passed to later tools |
| Ablated Harness (Visible without Handles) | MMBC -4.9% / HLE-VL -2.9% / MMSearch+ -3.2% | Shows images to model but removes reusable reference handles |
| **Data Generation Mechanism (Matched Budget)** | | |
| ODE Evolved Recipe (2K SFT / 4K RL) | SFT Avg. 36.1% / RL Avg. 39.0% (VDR 20.4%, FVQA 64.7%) | Rollout feedback steers difficulty and multi-step visual tool chains |
| Static Synthesis Baseline | Lower SFT gains / RL gains plateau or stagnate | Static recipes generate misaligned tasks outside the policy frontier |

### Key Findings
- **Persistent visual state is essential for multi-hop exploration**: On MMBC, which exhibits the highest secondary image-reuse rate, removing image handles causes a 4.9% absolute performance drop. Reused images are overwhelmingly consumed by `zoom_in` and `visual_search`, proving that deep search requires iterative visual refinement over newly discovered images.
- **Tool access does not imply tool competence**: Prompting Qwen3-VL with standard agent tools yields only ~24.8% average accuracy, lagging behind direct-reasoning proprietary models; training on ODE-curated trajectories unlocks strategic tool orchestration, boosting performance to 39.0% (8B) and 41.5% (30B).
- **Mode-specific evolution optimizes distinct data properties**: For SFT, ODE evolves trajectories with fewer redundant actions but higher visual density (increased intermediate tool images and image-input calls); for RL, ODE actively scales task complexity, shifting the Hard/Expert task proportion from 29% to 93% and driving rollouts toward longer, more grounded search trajectories.

## Highlights & Insights
- **Promoting visual evidence to first-class persistent variables**: Bypasses the limitation of traditional multimodal systems that restrict visual inputs to the initial prompt, allowing agents to iteratively accumulate and refine visual evidence throughout execution.
- **Closed-loop data generation with rollback capability**: Treats synthetic data construction as an adaptive optimization loop guided by policy rollout traces, pinpointing failures back to specific forward stages and rolling back parameter updates when over-complexity is diagnosed.
- **Broadly transferable architecture**: The Image Bank Reference Protocol provides an immediate, standardized blueprint for computer use, GUI navigation agents, and multimodal code interpreters requiring multi-turn image manipulation.

## Limitations & Future Work
- **High synthesis and verification cost**: Multi-stage web exploration, evidence graph generation, and multi-turn rollout evaluation with LLM judges make data generation considerably more compute-intensive than text-only pipelines.
- **Susceptibility to web environment noise**: Dependence on live external web retrieval and browsing means website deprecations, dynamic bot protections, or retrieval noise can introduce variability into task verification.
- **Future Directions**: Scaling closed-loop data evolution into self-play frameworks where visual search agents mutually discover and resolve complex multimodal tasks without human annotation.

## Related Work & Insights
- **vs MMSearch-R1 / WebWatcher**: Prior deep search agents rely on static synthetic cold-start data and pure outcome-based RL without supporting persistent visual state across tool calls; this work enables chained image reuse via Image Bank and dynamically adapts data generation to the policy's learning frontier.
- **vs DeepEyes / Thinking with Images**: Existing visual thinking works learn cropping and zoom operations on a single static image; this paper expands the visual workspace to incorporate 9 diverse tools and continuously evolving web-retrieved imagery.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the first persistent image-bank reference protocol for multimodal search alongside closed-loop on-policy data evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 8 deep search benchmarks, spanning two model scales (8B/30B), backed by rigorous ablations and trace diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual exposition, well-structured figures, and comprehensive appendix detailing end-to-end evolution traces.
- Value: ⭐⭐⭐⭐⭐ Establishes a robust foundation for building visual-native agents and solving the data calibration bottleneck in multimodal agent training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents](opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents.md)
- [\[NeurIPS 2026\] MiroEval: Benchmarking Multimodal Deep Research Agents in Process and Outcome](miroeval_benchmarking_multimodal_deep_research_agents_in_process_and_outcome.md)
- [\[NeurIPS 2026\] TRACER: Verifiable Generative Provenance for Multimodal Tool-Using Agents](tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents.md)
- [\[NeurIPS 2026\] MMSkills: Towards Multimodal Skills for General Visual Agents](mmskills_towards_multimodal_skills_for_general_visual_agents.md)
- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-Alignment via Black-Box On-Policy Distillation for Multimodal LLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft_to_rl_pre_alignment_via_black_box_on_policy_distillation_for_multimod/)

</div>

<!-- RELATED:END -->
