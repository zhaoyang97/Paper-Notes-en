---
title: >-
  [Paper Note] MMSkills: Towards Multimodal Skills for General Visual Agents
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Skills] Introduces MMSkills, coupling textual procedures with runtime state cards and multi-view keyframes under branch loading to boost visual agent decisions across GUI and game benchmarks.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multimodal Skills
  - Visual Agents
  - Branch Loading
date: 2026-10-30
content_hash: 53d938685f629cf6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmskills_towards_multimodal_skills_for_general_visual_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmskills_towards_multimodal_skills_for_general_visual_agents/) for clean math rendering, diagrams, and cross-venue search.

<!-- English edition: Terminology standardized via glossary + human reviewed -->

# MMSkills: Towards Multimodal Skills for General Visual Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13527](https://arxiv.org/abs/2605.13527)  
**OpenReview**: [https://openreview.net/forum?id=up4CskJQ0w](https://openreview.net/forum?id=up4CskJQ0w)  
**Code**: [https://github.com/zkangning/MMSkills_for_Visual_Agents](https://github.com/zkangning/MMSkills_for_Visual_Agents)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Skills, Visual Agents, Embodied & GUI Decision Making, Branch Loading, State Cards  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmskills_towards_multimodal_skills_for_general_visual_agents/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmskills_towards_multimodal_skills_for_general_visual_agents/)  

## TL;DR
Addressing the core bottleneck of conventional agent skill libraries that rely solely on textual specifications while missing state visual cues, MMSkills couples textual procedures with runtime state cards and multi-view keyframes, leveraging an automated trajectory generation pipeline and branch loading to substantially improve visual agent success and execution efficiency across GUI and game benchmarks.

## Background & Motivation
Reusable skills have emerged as a foundational substrate for expanding the operational horizons of large language models and multimodal agents, with mainstream frameworks storing recurring behaviors as prompts, executable code snippets, or structured action graphs. However, for general visual agents operating in complex graphical user interfaces (GUIs) or open-ended virtual game worlds (such as Minecraft or Super Mario), procedural knowledge is inherently multimodal. At each critical juncture, the agent must not only know "what action to execute", but also depend on fine-grained visual evidence to discern "whether the environment has reached a valid prerequisite state", "whether an application dialog has fully rendered", "whether an action triggered the expected state transition", or "whether the ultimate goal has been verified".

This heavy reliance on visual state creates a dilemma for existing skill representations. Purely textual skills, while flexible, become excessively verbose yet remain fundamentally underspecified, unable to unambiguously convey subtle visual grounding and verification cues across interface variations. Conversely, retaining raw demonstration trajectories (Demonstration Replay) preserves complete visual histories but results in lengthy, rigid, and instance-specific traces that generalize poorly to modified layouts; furthermore, injecting full demonstration sequences directly into the primary interaction context induces severe context bloat and causes the agent to over-anchor to reference screenshots rather than the live environment.

Resolving this tension requires formalizing structured multimodal procedural knowledge: extracting generalizable action workflows while explicitly binding procedural steps to state conditions, visible cues, and visual verification checks. **The core idea is to formalize reusable agent skills as multimodal skill packages (MMSkills) that bind textual procedures to runtime state cards and multi-view keyframes, and to introduce an offline trajectory generation pipeline alongside an inference-time branch-loading mechanism that isolates visual skill evidence inspection from the main execution trajectory.**

## Method

### Overall Architecture
The MMSkills framework comprises three synergistic components: a **multimodal skill package** that encapsulates reusable procedural and visual knowledge, an **agentic trajectory-to-skill generator** that distills packages from public non-evaluation rollouts, and a **branch-loaded multimodal skill agent** that performs gated evidence inspection in isolated execution contexts at runtime.

During the offline construction phase, the generator clusters interaction trajectories, induces candidate workflows, merges overlapping skills, grounds diagnostic frames, and performs meta-skill auditing. During online deployment, the visual agent first pre-recalls candidate skills relevant to the task instruction. When complex subgoals require procedural assistance, rather than polluting the main context with bulky image references, the system spawns a temporary branch. The branch selectively loads diagnostic state cards and view perspectives, aligns them with the active screen, and distills structured decision guidance tuple $G_t$ back to the primary agent, which then grounds executable actions on the live environment screenshot.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Task Instruction & Live Visual Observation"] --> B["Task-Level Candidate Skill Pre-recall"]
    B --> C["Branch Dispatch: Direct Action vs Skill Branch"]
    subgraph S1["Temporary Branch Loading & Environment Alignment"]
        direction TB
        D["Gated View Selection<br/>State Cards & View Types Filtering"] --> E["Branch Planning & Alignment<br/>Align References & Distill Guidance"]
    end
    C -->|Requires Skill Guidance| D
    E --> F["Structured Guidance Tuple G_t"]
    C -->|Standard Step| G["Main Policy Grounded Action Execution"]
    F --> G
    G --> H["Environment Execution & Trajectory Update"]
```

### Key Designs

**1. Multimodal Skill Package Representation: Deep Coupling of Procedures, State Cards, and Multi-View Keyframes**

Conventional skills treat instructions as simple text workflows, leaving agents prone to blind misclicks during interface delays or UI variations. MMSkills formalizes each reusable skill as a state-conditioned package $M = (D, P, \mathcal{S}, \mathcal{K})$, where $D$ represents a compact descriptor, $P$ is a reusable textual procedure, $\mathcal{S}=\{S_j\}_{j=1}^m$ denotes a set of runtime state cards, and $\mathcal{K}=\{K_j\}_{j=1}^m$ is the aligned collection of multi-view keyframe bundles. Each state card $S_j$ explicitly links a procedural stage to activation prerequisites, avoidance constraints, diagnostic visual cues, verification evidence, and available view formats:

$$S_j = (\text{when\_to\_use}_j, \text{when\_not\_to\_use}_j, \text{visible\_cues}_j, \text{verification\_cue}_j, \mathcal{V}_j)$$

The multi-view keyframe bundle supports four distinct view types: $\mathcal{V} = \{\text{full\_frame}, \text{focus\_crop}, \text{before}, \text{after}\}$. Full-frame views preserve global window context, focus crops isolate tiny but critical UI controls or indicators, and before/after transition views visually manifest state changes. This decoupled design transforms passive screenshots into an active decision support system, empowering the agent to dynamically decide when to follow, skip, or verify intermediate steps.

**2. Trajectory-to-Skill Generator with Meta-Skill Auditing: Automated Experience Compression and Quality Gates**

Extracting standardized multimodal skills from diverse public interaction rollouts poses substantial challenges in boundary detection and visual relevance filtering. Driven by a reusable multimodal-skill-factory meta-skill $\mathcal{F}$, the generator operates across five structured phases: Phase 0 embeds task instructions and metadata to form semantically coherent clusters; Phase 1 deploys an LLM agent to propose atomic skill boundaries and completion conditions, compiling a domain planning table; Phase 2 merges redundant candidates and prunes overly broad umbrella skills; Phase 3 drafts text descriptors and skeleton state cards without reading raw images; and Phase 4 grounds real non-test frames, crops local focus regions, and packages multi-view bundles under strict visual grounding policies. The meta-skill factory enforces rigorous quality gates and schema compliance, ensuring that stored skill packages remain compact and informative rather than accumulating uncurated demonstration bloat.

**3. Branch-Loaded Inference: Isolating Visual Context Competition and Suppressing Over-Anchoring**

Directly concatenating multiple state cards and reference screenshots into the primary trajectory context triggers severe token bloat, inflated latency, and a critical cognitive pathology termed visual over-anchoring, where models hallucinate reference coordinates onto the live interface. To prevent this, MMSkills introduces a two-stage branch-loading mechanism: Stage 1 ("Gated View Selection") consults the current observation $O_t$, history $H_{t-1}$, and text procedure $P_t$ to selectively retrieve only the relevant card indices $J_t$ and required view subsets $R_{t,j}$, omitting image loading altogether when textual conditions suffice. Stage 2 ("Branch Planning") aligns selected visual evidence against the live screen within an isolated sub-agent branch, distilling and returning a compact guidance tuple:

$$G_t = (\text{applicable}_t, \text{subgoal}_t, \text{plan}_t, \text{do\_not\_do}_t, \text{verify}_t)$$

The main agent consumes $G_t$ purely as high-level decision support while generating concrete mouse and keyboard actions strictly grounded on the current live observation $O_t$, eliminating visual interference across contexts.

### A Worked Example
Consider a LibreOffice Calc spreadsheet task requiring chart generation and data series configuration: upon opening the Chart Wizard, the sub-dialog takes a brief moment to initialize its fields. Rather than making blind exploratory clicks, the main agent requests skill consultation. The branch selector accesses the chart wizard state card, noting `visible_cues` that require "confirming the source data range is highlighted with dashed borders and the step navigation panel is active", and loads only the local focus crop of the wizard dialog. The branch model compares this crop against the live screen, identifies that the wizard has successfully rendered, and returns structured guidance $G_t$: `applicable: true`, `subgoal: proceed to data series formatting`, `do_not_do: do not repeatedly click the Finish button before data ranges are verified`. With this grounded guidance, the main agent executes the correct next step with high confidence, avoiding crash-inducing click loops.

## Key Experimental Results

### Main Results
The framework was evaluated across authentic desktop GUI environments (OSWorld, macOSWorld) and open-world visual games (VAB-Minecraft, Super Mario Bros), covering leading closed-source frontier models and strong open-weights multimodal baselines.

| Base Model | Skill Condition | OSWorld Overall Acc. (%) | macOSWorld Overall Acc. (%) | Minecraft Success (%) | Mario Total Reward |
|---|---|---|---|---|---|
| **Gemini 3.1 Pro** | No skill | 44.08 | – | – | – |
| | Text-only | 40.76 | – | – | – |
| | **MMSkills** | **50.11** (+6.03) | – | – | – |
| **Gemini 3 Flash** | No skill | 36.65 | 55.94 | 67.24 | 766.67 |
| | Text-only | 40.27 | 53.85 | 68.96 | 912.00 |
| | **MMSkills** | **47.97** (+11.32) | **65.73** (+9.79) | **73.28** (+6.04) | **1081.33** (+314.66) |
| **Qwen3-VL-235B** | No skill | 21.34 | 47.55 | 52.59 | 955.50 |
| | Text-only | 28.57 | 43.36 | 55.17 | 1138.25 |
| | **MMSkills** | **39.17** (+17.83) | **51.75** (+4.20) | **62.07** (+9.48) | **1514.25** (+558.75) |
| **GLM-5V** | No skill | 28.71 | 34.97 | 56.03 | 1191.50 |
| | Text-only | 36.61 | 51.75 | 61.20 | 1218.00 |
| | **MMSkills** | **38.51** (+9.80) | **51.75** (+16.78) | **68.10** (+12.07) | **1384.50** (+193.00) |
| **Qwen3-VL-8B** | No skill | 10.78 | 6.29 | 23.28 | 928.75 |
| | Text-only | 14.93 | 4.90 | 29.31 | 997.25 |
| | **MMSkills** | **25.40** (+14.62) | **6.29** (+0.00) | **38.79** (+15.51) | **1128.75** (+200.00) |

### Ablation Study
Ablation experiments evaluated the relative impact of each constituent component within the multimodal skill package and the architectural design choices of branch loading (measured in absolute percentage gains over the no-skill baseline on OSWorld and VAB-Minecraft):

| Configuration | Key Modification | Loading Strategy | Empirical Impact & Mechanism |
|---|---|---|---|
| **Full MMSkills** | Complete package: state cards + multi-view keyframes | Two-stage branch loading (dynamic view gating) | **Strongest performance**: achieves maximum gains across both GUI and game tasks |
| w/o State Cards | Retains only textual procedures and reference images | Branch loading | Sharp performance drop; missing applicability criteria causes severe false activations |
| w/o Visual Keyframes | Retains textual procedures and state card logic (text only) | Branch loading | Outperforms baseline text skills, but lacks fine-grained visual alignment evidence |
| Direct Full Loading (Direct-full) | Complete skill package with all images and cards | Directly inserted into main agent context | **Severe degradation**: context overflow and catastrophic visual over-anchoring |
| Direct Gated Loading (Direct-select) | Filtered state cards and keyframes from view selection | Directly inserted into main agent context | Outperforms uncurated loading, but still inferior to branch-isolated planning |
| Text Branch Loading (Text-branch) | Text-only procedural instructions | Branch loading | Consistently superior to direct text insertion, proving the benefit of isolated planning |

### Key Findings
- **Drastic Trajectory Shortening and Reduced Trial-and-Error**: MMSkills not only increase overall task completion rates but also significantly reduce execution steps (e.g., cutting average OSWorld steps for Qwen3-VL-235B from 15.22 to 9.87, a net reduction of 5.35 steps). While text-only skills often add exploratory overhead due to ambiguous descriptions (+2.53 steps on Gemini 3 Flash), multimodal state grounding provides direct, unambiguous pathways to the target state.
- **Suppression of Repetitive Actions and Grounded Behavioral Shifts**: Granular action distribution analysis demonstrates that MMSkills suppress repetitive loops (exact duplicate actions in Qwen3-VL-235B dropped from 21.8% to 6.2%). Furthermore, blind GUI clicking behavior fell from 75.8% to 63.7%, accompanied by substantial increases in structured keyboard inputs and explicit task completion declarations (DONE actions).
- **Dominance of Focused Visual Cues**: Runtime analysis of view selection revealed that local focus crops (focus_crop) accounted for the overwhelming majority of retrieved visual evidence (e.g., selected 241 times versus 79 full frames for Gemini 3 Flash on OSWorld), underscoring that visual decision-making depends primarily on fine-grained local state diagnostics rather than redundant global backgrounds.

## Highlights & Insights
- **Formalized Multimodal Procedural Representation**: The paper departs from naive screenshot attachment or full video trajectory storage, pioneering a state-conditioned package coupling executable workflows, state cards with explicit positive/negative preconditions, and multi-view visual evidence.
- **Progressive Disclosure via Branch Loading**: The two-stage branch architecture resolves the fundamental trade-off between multimodal skill richness and context pollution, serving as a clean blueprint for incorporating heavy multimodal memory into long-horizon agents.
- **Pronounced Disproportionate Gains for Smaller Models**: External multimodal knowledge demonstrated remarkable utility for smaller open-weights models (e.g., Qwen3-VL-8B leaping from 10.78% to 25.40% on OSWorld), indicating that explicit visual procedural guidance effectively compensates for limited internal model priors.

## Limitations & Future Work
- **Reliance on Quality Non-Evaluation Trajectory Coverage**: The automated generator relies on existing interaction rollouts; constructing high-utility skills for completely novel software ecosystems without seed demonstrations remains challenging.
- **Grounding Sensitivity in Offline Generation**: Phase 4 visual grounding is performed by automated vision models; any bounding box misalignment or noisy crop selection during offline curation can propagate ambiguous cues to the runtime branch.
- **Latency Overhead from Branch Invocations**: While branch loading saves overall environment interaction turns, launching auxiliary branch planning calls increases per-step wall-clock latency; future iterations could explore end-to-end skill distillation or adaptive invocation gating.

## Related Work & Insights
- **vs CUA-Skill / SkillWeaver**: CUA-Skill and SkillWeaver construct parameterized code-level skills and API graphs for computer use and web navigation; MMSkills treats visual state verification, localized visual cues, and multi-view comparison as first-class citizens in skill representation.
- **vs Mirage-1 / XSkill**: Mirage-1 investigates hierarchical multimodal skills with search-based planning, and XSkill accumulates continually learned experiences; MMSkills uniquely isolates procedural logic into state cards with explicit transition keyframes and introduces isolated branch planning to eliminate visual over-anchoring.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates state cards with multi-view keyframes for agent skills and designs the branch-loading paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluations across two OS platforms (OSWorld, macOSWorld) and two complex visual games with six diverse model architectures, accompanied by detailed ablation and behavioral trajectory audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative structure, crisp mathematical formulation, and well-designed conceptual diagrams.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, highly scalable framework for transforming multimodal agents from trial-and-error exploration into structured experience-driven execution.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents](towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents.md)
- [\[NeurIPS 2026\] TRACER: Verifiable Generative Provenance for Multimodal Tool-Using Agents](tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents.md)
- [\[NeurIPS 2026\] OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents](opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents.md)
- [\[ECCV 2026\] How to Teach Large Multimodal Models New Skills](https://en.papernotes.org/ECCV2026/multimodal_vlm/how_to_teach_large_multimodal_models_new_skills/)
- [\[NeurIPS 2026\] EgoBench: An Interactive Egocentric Multimodal Benchmark for Tool-Using Agents](egobench_an_interactive_egocentric_multimodal_benchmark_for_tool_using_agents.md)

</div>

<!-- RELATED:END -->
