---
date: 2026-10-28
content_hash: 9ccd937a369445c2
description: '[NeurIPS 2026][LLM Agent][3D Code Generation] 3DCodeBench introduces
  a comprehensive benchmark spanning 212 semantic categories and 26K multimodal prompt-code-mesh
  triplets paired with the 3DCodeArena human preference platform, systematically dissecting
  the execution capabilities, API adaptabilities, and physical plausibility bottlenecks
  of 12 frontier VLMs.'
tags:
- NeurIPS 2026
- LLM Agent
- 3D Code Generation
- Procedural Modeling
- Vision-Language Models
- Agent Evaluation
- Blender
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/3dcodebench_benchmarking_agentic_procedural_3d_modeling_via_code/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/3dcodebench_benchmarking_agentic_procedural_3d_modeling_via_code/) for clean math rendering, diagrams, and cross-venue search.

# 3DCodeBench: Benchmarking Agentic Procedural 3D Modeling Via Code

**Conference**: NeurIPS 2026  
**arXiv**: [2606.01057](https://arxiv.org/abs/2606.01057)  
**OpenReview**: [https://openreview.net/forum?id=P7NuAH00OC](https://openreview.net/forum?id=P7NuAH00OC)  
**Code**: [https://3dcodebench.com](https://3dcodebench.com)  
**Area**: LLM Agent  
**Keywords**: 3D Code Generation, Procedural Modeling, Vision-Language Models, Agent Evaluation, Blender  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/3dcodebench_benchmarking_agentic_procedural_3d_modeling_via_code/](https://en.papernotes.org/NeurIPS2026/llm_agent/3dcodebench_benchmarking_agentic_procedural_3d_modeling_via_code/)  

## TL;DR
3DCodeBench introduces a comprehensive benchmark spanning 212 semantic categories and 26K multimodal prompt-code-mesh triplets paired with the 3DCodeArena human preference platform, systematically dissecting the execution capabilities, API adaptabilities, and physical plausibility bottlenecks of 12 frontier VLMs.

## Background & Motivation
Procedural 3D modeling via executable code is a cornerstone of digital creation, industrial design, and physically realistic simulation environments for robotics and embodied AI. Compared to neural 3D field generators, procedural code provides deterministic compilation, engine-ready meshes, and seamless parametric editability. However, manually authoring procedural assets requires deep expertise across domain-specific API syntax, geometric node graphs, and code-level spatial reasoning. While the emergence of Vision-Language Models (VLMs) and autonomous coding agent harnesses has opened up the potential for natural-language-driven 3D modeling, the community has lacked a rigorous, standardized benchmark to assess these capabilities.

Existing evaluation approaches suffer from four critical deficiencies: first, severe scarcity of aligned procedural data, as static mesh repositories such as ShapeNet and Objaverse lack the underlying procedural code; second, insufficient geometric complexity in existing environments, where BlenderGym restricts tasks to scene editing and VoxelCodeBench limits objects to primitive voxel grids; third, reliance on single-shot evaluations that bypass the iterative refinement and execution-error feedback intrinsic to real-world 3D workflows; and fourth, the absence of standardized perceptual metrics coupled with real human preference evaluations.

Bridging these gaps requires a realistic, production-grade procedural benchmark supporting multi-turn agentic loops and calibrated against human judgment. **The core idea is to distill deeply nested procedural factories from Infinigen into standalone Blender 5.0 scripts via an agentic curation pipeline, yielding 3DCodeBench with 212 categories and 26K code triplets, accompanied by 3DCodeArena to benchmark 12 frontier VLMs across executability, geometric fidelity, and human preference rankings.**

## Method

### Overall Architecture
3DCodeBench formulates procedural 3D generation as an agentic code synthesis problem: conditioned on an input prompt $c$ (natural language descriptions or 4 canonical multi-view reference images), a policy $\pi$ synthesizes a standalone Blender 5.0 Python script $f_{\pi} = \pi(c)$, which a deterministic sandboxed operator $\mathcal{E}$ executes into a 3D mesh $M_{\pi} = \mathcal{E}(f_{\pi})$. The framework evaluates policies across both single-shot ($T=1$) and multi-turn refinement ($T>1$) settings, isolating code executability from geometric shape quality.

The overall architecture comprises three primary pillars: an agentic data curation pipeline that decouples deeply nested factories into verified standalone triplets, a dual-track automated metric evaluation suite, and a public pairwise human-vote arena named 3DCodeArena.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Condition Input<br/>Text Prompt / 4-View Reference Images"] --> B["Procedural Code Generation & Execution<br/>VLM Policy Synthesizes Standalone Script in Blender 5.0"]
    B --> C["Agentic Multi-Turn Self-Critique & Refinement<br/>Sandbox Traceback Retry / Visual Self-Critique"]
    C --> D["Dual-Track Quality Metric Suite<br/>SigLIP-2 / DINOv3 / Chamfer / Uni3D"]
    D --> E["3DCodeArena Human Preference Platform<br/>Neutral Material Blind Comparison / Bradley-Terry Elo"]
```

### Key Designs

**1. Agentic Data Curation Pipeline: Decoupling Complex Procedural Factories**
Industrial procedural factories like Infinigen rely on heavily entangled dependencies and external helper libraries, making direct standalone evaluation infeasible. To overcome this, the authors develop an automated curation agent backed by a Skills Library, an Experience Library, and Human-in-the-Loop Verification. The Skills Library supplies specialized tools including a Code Simplifier that removes redundant boilerplate while preserving geometry, a sandboxed Blender 5.0 Simulator that catches syntax and runtime exceptions, and a Visual Critic that verifies multi-view rendering alignment. The Experience Library maintains dynamic deduplication catalogs, modular part-assembly patterns, and Blender 5.0 API migration tables to resolve deprecated functions preemptively. All generated triplets undergo rigorous human auditing, ensuring a clean benchmark of 212 categories (averaging 531 lines of code per script) and a broader fine-tuning corpus of 26K paired triplets.

**2. Procedural Code Generation & Execution: Sandboxed Deterministic Compilation**
Model-synthesized scripts must execute deterministically inside an isolated, network-disabled Blender 5.0 environment under a 240-second timeout. Formally, binary executability is defined as:
$$\mathrm{Exec}_{i} = \mathbb{I}\bigl[\mathcal{E}(f_{\pi,i}) \neq \emptyset \;\wedge\; |\mathrm{Mesh}(\mathcal{E}(f_{\pi,i}))| \ge 1\bigr]$$
Execution failures are strictly categorized into mutually exclusive stages: syntax and runtime exceptions (ERR_EXEC), empty scenes lacking mesh objects (ERR_NO_MESH), multi-view rendering failures (ERR_RENDER), or timeout expirations (ERR_TIMEOUT). Tracking these exception fingerprints reveals systematic knowledge gaps, such as outdated Blender 4.x API calls.

**3. Dual-Track Quality Metric Suite: Decoupling Executability from Shape Quality**
To prevent failing scripts from skewing geometric evaluations, all metrics are computed under both conditional aggregation (averaged strictly over instances where $\mathrm{Exec}=1$, measuring raw geometric competence) and penalized aggregation (assigning 0 for execution failures, with Chamfer Distance penalized by $1.5 \times \max$). In multi-view rendering, 4 canonical viewpoints ($45^\circ, 135^\circ, 225^\circ, 315^\circ$) are evaluated using SigLIP-2 for semantic correspondence and DINOv3 (ViT-L/16) for fine structural alignment on untextured models. For 3D shape evaluation on exported GLBs, a 4-yaw rotation-invariant symmetric Chamfer Distance and Uni3D point-cloud embeddings (mapped to a shared 1024-dimensional cross-modal latent space) measure continuous surface fidelity.

**4. 3DCodeArena Human Preference Platform: Blind Pairwise Elo Rankings**
To eliminate visual biases introduced by arbitrary colors, textures, and lighting, 3DCodeArena provides an LMSYS-style blind pairwise evaluation platform. Exported meshes are rendered in an interactive viewer with a uniform neutral-gray material (MeshStandardMaterial: color 0xb8b8bc, roughness 0.7, metalness 0, double-sided). Human voters freely orbit and zoom before selecting between Model A, Model B, Tie, or Both Bad. Elo ratings are computed via Bradley-Terry Maximum Likelihood Estimation with 1000-resample bootstrap 95% confidence intervals, recentered to 1000 Elo, maintaining independent leaderboards for text-to-3D and image-to-3D.

**5. Agentic Multi-Turn Self-Critique & Refinement: Closing the Loop via Execution Feedback**
Moving beyond single-shot prompting, the framework implements two multi-turn paradigms. First, a stateless error-feedback retry loop captures truncated stderr tracebacks (head 70% + tail 30%, capped at 3K characters) and grants up to two additional attempts. Second, fully autonomous coding-agent harnesses (such as Claude Code, Gemini CLI, and Codex CLI) are provided with a dedicated scratchpad and a 600-900 second wall-clock budget to write, execute, inspect, and debug scripts. While execution-traceback feedback resolves approximately 90% of localized API mismatches, the deeper geometric cohesion of the output remains bounded by the foundation model's intrinsic 3D spatial reasoning.

## Key Experimental Results

### Main Results
The 12 frontier models evaluated on the 212 high-complexity categories of 3DCodeBench at their optimal thinking budgets yield the following performance profiles (averaged across text-to-3D and image-to-3D tracks):

| Model | Exec. ↑ | SigLIP-2 (cond) ↑ | DINOv3 (cond) ↑ | Chamfer ↓ | Uni3D 3D-3D ↑ | 3DCodeArena ELO ↑ | Cost / Query ($) |
|---|---|---|---|---|---|---|---|
| **GPT-5.5** | **0.906** | **0.834** | **0.576** | **0.059** | 0.562 | **1,163** | 0.28 |
| **Gemini 3.1 Pro** | 0.725 | 0.824 | 0.569 | 0.069 | **0.567** | 1,147 | 0.19 |
| **Gemini 3.5 Flash** | 0.464 | 0.824 | 0.563 | 0.068 | 0.519 | 1,119 | 0.04 |
| **GPT-5.4** | 0.866 | 0.817 | 0.560 | 0.064 | 0.552 | 1,074 | 0.18 |
| **Gemini 3 Flash** | 0.481 | 0.810 | 0.528 | 0.067 | 0.543 | 1,039 | 0.02 |
| **Claude Sonnet 4.6** | 0.804 | 0.813 | 0.551 | 0.068 | 0.525 | 1,015 | 0.26 |
| **Claude Opus 4.7** | 0.910 | 0.814 | 0.545 | 0.067 | 0.490 | 1,006 | 0.08 |
| **Gemma 4 31B** | 0.582 | 0.801 | 0.518 | 0.076 | 0.494 | 952 | free |
| **GPT-5.4 mini** | 0.731 | 0.803 | 0.526 | 0.070 | 0.506 | 951 | 0.10 |
| **Gemini 3.1 Flash Lite**| 0.575 | 0.778 | 0.496 | 0.077 | 0.445 | 877 | 0.01 |
| **Gemma 4 26B** | 0.517 | 0.786 | 0.483 | 0.077 | 0.435 | 859 | free |
| **Claude Haiku 4.5** | 0.502 | 0.761 | 0.413 | 0.095 | 0.363 | 799 | 0.02 |

### Ablation Study: Multi-Turn Feedback & Coding Agent Harnesses
Evaluating the impact of multi-turn traceback retries (up to 2 retries) and full autonomous coding agent harnesses shows substantial gains in executability and penalized metric quality:

| Model / Regime | Setting | Exec. ↑ | Δ Exec. (pp) | Δ SigLIP-2 (penal) ↑ | Δ Chamfer (penal) ↓ | Δ Uni3D 3D-3D (penal) ↑ |
|---|---|---|---|---|---|---|
| **GPT-5.5** | Multi-Turn Retry | 1.000 | +9.4 | +0.040 | -0.129 | +0.086 |
| **GPT-5.4** | Multi-Turn Retry | 1.000 | +13.4 | +0.066 | -0.117 | +0.084 |
| **Claude Opus 4.7** | Multi-Turn Retry | 1.000 | +9.0 | +0.033 | -0.084 | +0.056 |
| **Claude Sonnet 4.6** | Multi-Turn Retry | 0.993 | +18.9 | +0.068 | -0.130 | +0.058 |
| **Gemini 3.1 Pro** | Multi-Turn Retry | 0.993 | +29.5 | +0.145 | -0.193 | +0.130 |
| **Gemini 3.5 Flash** | Multi-Turn Retry | 0.946 | +46.7 | +0.201 | +0.036 | +0.212 |
| **Gemini 3 Flash** | Multi-Turn Retry | 0.936 | +38.9 | +0.208 | -0.009 | +0.006 |
| **11-Model Aggregate** | Multi-Turn Retry | 0.972 | +28.0 | +0.128 | -0.079 | +0.069 |
| **8-Model Average** | Single-Turn Baseline | 0.716 | — | 0.173 (cond) | 0.071 (cond) | 0.506 (cond) |
| **8-Model Average** | Coding Agent Harness | **0.995**| **+27.9** | 0.163 (cond) | 0.071 (cond) | 0.494 (cond) |

### Key Findings
- **High Correlation Between Perception Metrics and Human Preference**: Automated multi-view visual similarity reliably predicts human preference Elo ratings. SigLIP-2 view similarity exhibits the strongest linear correlation (Pearson $r=0.964$), while DINOv3 achieves the strongest rank correlation (Spearman $\rho=0.972$), confirming that scalable vision-based automated evaluations effectively substitute for costly human scoring.
- **Physical Plausibility as the Ultimate Bottleneck**: While multi-turn feedback and agent harnesses propel code executability to 97%–100%, successful compilations still frequently produce disconnected floating parts, inverted normals, and unnatural spatial proportions, indicating that understanding physical-world 3D geometry remains the true barrier.
- **Test-Time Scaling Dynamics**: Allocating higher reasoning budgets drastically benefits lightweight models (e.g., Gemini 3.1 Flash Lite gains ~19 executability points) by allowing them to pre-verify API constraints, whereas frontier models (Claude Opus 4.7, GPT-5.5) plateau early.
- **Coding Harnesses Fix Syntax but Not Geometric Quality**: Autonomous agent harnesses raise executability to 99.5%, but conditional shape metrics on successfully compiled meshes remain essentially flat ($\Delta \text{SigLIP-2} = -0.010$, $\Delta \text{Uni3D} = -0.003$), indicating that current coding agents resolve localized syntax bugs rather than structurally refining underlying geometric concepts.

## Highlights & Insights
- **First Code-Centric 3D Benchmark at Scale**: 3DCodeBench transitions 3D evaluation from static voxel/implicit field representations to hundreds of lines of executable, parametric Python scripts, bridging LLM code intelligence with procedural digital content creation.
- **Geometry-Only Preference Evaluation via 3DCodeArena**: Enforcing uniform gray shading and interactive orbital viewing in 3DCodeArena isolates structural shape fidelity from neural surface texture artifacts, establishing unbiased ground-truth human rankings.
- **Critical Caveat for Intermediate Visual Generation**: Adding an intermediate text-to-image generator (e.g., Nano Banana Pro) causes smaller models to regress due to visual ambiguity and excessive complexity, benefiting only high-capacity models that are explicitly re-anchored on the original text.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: 3DCodeBench focuses primarily on single-object procedural generation, without yet extending to multi-asset scene composition with complex physical interactions. Additionally, execution is currently tied to Blender 5.0 rather than cross-platform software like Houdini or Unreal Engine.
- **Future Directions**: Developing interactive agent sandboxes with real-time geometric feedback and utilizing the curated 26K procedural dataset for fine-tuning open-weight 3D coding specialists.

## Related Work & Insights
- **vs Infinigen / BlenderProc / ProcTHOR**: While these procedural systems generate large-scale synthetic scenes, their generation code is deeply entangled and lacks standardized evaluation APIs; 3DCodeBench extracts modular, standalone procedural tasks.
- **vs BlenderGym / CADBench**: BlenderGym focuses on editing pre-existing scenes and CADBench targets basic mechanical shapes; 3DCodeBench evaluates from-scratch synthesis of intricate organic and industrial assets.
- **vs 3DGen-Bench**: 3DGen-Bench measures human preference exclusively on neural text-to-3D outputs without a code representation; 3DCodeBench unites executable code generation, automated metrics, and human preference arenas.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark establishing procedural 3D code generation with double-blind human Elo evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous analysis across 12 frontier models, ablation of multi-turn feedback, native agent harnesses, and thinking budgets.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid formulation, thorough appendix documentation, and rigorous metric design.
- Value: ⭐⭐⭐⭐⭐ Highly influential foundation for advancing autonomous 3D digital content creation, simulation engineering, and embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Modeling Others' Minds as Code](../../ICLR2026/llm_agent/modeling_others_minds_as_code.md)
- [\[NeurIPS 2026\] PhotoFlow: Agentic 3D Virtual Photography Missions](https://en.papernotes.org/NeurIPS2026/llm_agent/photoflow_agentic_3d_virtual_photography_missions/)
- [\[ACL 2026\] Mem^p: Exploring Agent Procedural Memory](../../ACL2026/llm_agent/memp_exploring_agent_procedural_memory.md)
- [\[ECCV 2026\] AGE: Agentic Gaussian Editing in 3D Scenarios](https://en.papernotes.org/ECCV2026/llm_agent/age_agentic_gaussian_editing_in_3d_scenarios/)
- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv_search_benchmarking_interleaved_multimodal_agentic_search.md)

</div>

<!-- RELATED:END -->
