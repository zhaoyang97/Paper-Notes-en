---
title: >-
  [Paper Note] GenEvolve: Self-Evolving Image Generation Agents via Tool-Orchestrated Visual Experience Distillation
description: >-
  [NeurIPS 2026][Image Generation][Agentic T2I] Models image generation as tool-orchestrated visual trajectories with on-policy visual experience distillation and GRPO for self-evolving generation agents.
tags:
  - Image Generation
  - Image Generation
  - Agentic T2I
  - Visual Experience Distillation
  - Tool Orchestration
date: 2026-10-28
content_hash: ae2dca75938259c9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp/) for clean math rendering, diagrams, and cross-venue search.

# GenEvolve: Self-Evolving Image Generation Agents via Tool-Orchestrated Visual Experience Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.21605](https://arxiv.org/abs/2605.21605)  
**OpenReview**: [https://openreview.net/forum?id=1wiUEkM8XE](https://openreview.net/forum?id=1wiUEkM8XE)  
**Paper**: [https://arxiv.org/abs/2605.21605](https://arxiv.org/abs/2605.21605)  
**Code**: [https://ephemeral182.github.io/GenEvolve/](https://ephemeral182.github.io/GenEvolve/)  
**Area**: Image Generation  
**Keywords**: Image Generation Agents, Tool Orchestration, Visual Experience Distillation, On-Policy Self-Distillation, Multimodal Trajectory Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp/](https://en.papernotes.org/NeurIPS2026/image_generation/genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp/)  

## TL;DR
GenEvolve reformulates open-ended image generation as a tool-orchestrated multi-turn visual trajectory learning task, distilling five-slot structured visual experience extracted from best-worst trajectory pairs into a privileged teacher branch to enable self-evolving generation agents via on-policy self-distillation and GRPO.

## Background & Motivation
With the rapid evolution of diffusion transformers and unified autoregressive multimodal foundation models, open-ended image generation has expanded well beyond simple text-to-image synthesis. Real-world generation requests frequently involve missing long-tail or current factual knowledge, subject-specific visual appearance matching, multi-source visual evidence synthesis, typographic layout, and physical plausibility constraints. Although modern downstream image generators (e.g., FLUX, SD-3.5, Qwen-Image) exhibit powerful generative priors, they remain largely reactive: they cannot autonomously identify factual knowledge gaps, judge when to acquire external evidence, select reliable visual references, activate targeted generation skills, or learn from visual failures to steer subsequent behavior.

Recent agentic image-generation systems have explored multi-turn reasoning, tool invocation, memory modules, and reflection mechanisms (such as GenAgent, Gen-Searcher, ORIG, and Maestro). However, existing methods typically treat image generators as black boxes wrapped in external workflows, optimizing trajectories primarily through image-level scalar rewards. Scalar rewards indicate which rollout achieved higher perceptual or factual fidelity, but they fail to provide causal attribution: they cannot explain whether an improved visual outcome stemmed from a better search query, more representative reference images, or specific constraint composition. Consequently, long generation trajectories face severe credit assignment bottlenecks, limiting the synergy between agent policies and downstream generative engines.

To resolve this limitation, this paper formalizes the entire generation process as an observable, trainable multi-turn trajectory that couples external evidence gathering, reference selection, skill activation, and prompt-reference program synthesis. **Core idea: model image generation as tool-orchestrated visual trajectories, abstract best-worst trajectory contrasts into five-slot structured visual experience injected exclusively into a privileged teacher branch, and optimize the agent policy via on-policy visual experience self-distillation (SDL) alongside group-relative policy optimization (GRPO).**

## Method

### Overall Architecture
GenEvolve frames each image generation request as an observable, multi-turn tool-orchestrated trajectory. Given a user request $x$, the student agent operates in a ReAct-style loop, deciding at each step whether to query external web text, retrieve candidate reference images, or activate internal generation knowledge skills. The final agent output is an executable prompt-reference generation program $z = (g, R)$, which feeds into an off-the-shelf reference-conditioned generator to render the image. During self-evolution training, the system samples multiple rollouts per request, evaluates them with dual image/text rewards, and isolates the best and worst trajectories. A multimodal judge abstracts their contrast into structured visual experience, which is stored in a prompt-keyed memory and provided exclusively to a privileged teacher branch. The student policy is then updated via a joint objective combining trajectory-level GRPO and token-level on-policy self-distillation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Generation Request x"] --> B["Tool-Orchestrated Trajectory Sampling<br/>Text Search / Image Search / Skill Activation"]
    B --> C["Prompt-Reference Program Synthesis<br/>z = (g, R) & Conditional Generator Rendering"]
    C --> D["Dual Reward Evaluation & Pairwise Contrast Mining<br/>Scalar Reward & Best-Worst Trajectory Identification"]
    D --> E["Structured Visual Experience Extraction<br/>Five-Slot Distillation: Search / Know / Ref / Prompt / Fail"]
    E --> F["Privileged Teacher Rescoring & On-Policy Self-Distillation<br/>Joint GRPO Advantage & Token-Level Reverse-KL Loss"]
    F -->|Closed-Loop Self-Evolution Policy Update| B
```

### Key Designs

**1. Tool-Orchestrated Trajectory Sampling: Structuring Generation into Auditable Multi-Turn Actions**

Rather than treating prompt modification as a single-step textual rewrite, GenEvolve explicitly unfolds the pre-generation phase into multi-turn observable decisions across three tool families. External textual search `search(q)` retrieves grounding facts, entity names, dates, and historical specifications; visual search `image_search(q)` retrieves candidate images with previews, URLs, and local cache paths; and internal generation knowledge query `query_knowledge(skill_name)` dynamically activates modular expert priors across eight visible failure dimensions (text rendering, spatial layout, anatomy/body coherence, aesthetic drawing, attribute binding, creative drawing, physical consistency, and quantity counting). At turn $t$, the agent acts under its accumulated trajectory history:
$$h_t = (x, a_1, o_1, \ldots, a_{t-1}, o_{t-1})$$
where $a_t \sim \pi_\theta(a \mid h_t)$ and $o_t \sim \mathcal{T}_{a_t}(o \mid h_t)$. This action space ensures the agent learns not only what prompt to construct, but dynamically discovers when external evidence is required, what queries to issue, and when evidence collection should terminate.

**2. Prompt-Reference Program Synthesis: Structured Constraint Binding with Dual Reward Feedback**

To avoid exposing transient retrieval identifiers or brittle absolute URLs to the downstream generator, the agent synthesizes an executable program $z = (g, R)$, where $R = \{r_1, \ldots, r_k\}$ is an ordered subset of selected local reference images and $g$ is a natural language generation prompt. The prompt refers to references strictly via ordinal phrases (e.g., "the first reference image") and binds heterogeneous constraints into a unified generation specification:
$$C = C_{\mathrm{user}} \cup C_{\mathrm{fact}} \cup C_{\mathrm{ref}} \cup C_{\mathrm{know}} \cup C_{\mathrm{avoid}}$$
A reference-conditioned generator produces the output image $\hat{y} = G(g, R)$. The trajectory is guided by dual reward feedback:
$$R = (1 - \alpha) R_{\mathrm{img}} + \alpha R_{\mathrm{text}}$$
where $R_{\mathrm{img}}$ measures visual correctness, faithfulness, text rendering accuracy, and aesthetics via a KScore-style evaluator, while $R_{\mathrm{text}}$ acts as a program sufficiency reward verifying whether $z$ contains sufficient factual groundings, ordinal bindings, and execution constraints to reliably reproduce the target concept.

**3. Structured Visual Experience Extraction: Multi-Slot Distillation with Source-Prompt Bundle Retrieval**

To convert uninformative scalar rewards into actionable, reusable guidance, GenEvolve contrasts the highest-reward trajectory $\tau^+$ and lowest-reward trajectory $\tau^-$ among $K$ rollouts for the same request. When the margin $\Delta = R(\tau^+) - R(\tau^-) \ge \delta_{\min}$, a multimodal VLM judge inspects the paired traces, programs, and visual diagnostics to extract structured lessons into five semantic slots:
$$M = \{M_{\mathrm{search}}, M_{\mathrm{know}}, M_{\mathrm{ref}}, M_{\mathrm{prompt}}, M_{\mathrm{fail}}\}$$
These slots capture query decomposition adjustments, knowledge module invocation rationales, reference selection filtering, prompt-reference synthesis patterns, and failure avoidance rules. The extracted experience is stored in a prompt-keyed memory indexed by source-prompt text embeddings (via Qwen3-Embedding-0.6B). When a training prompt arrives, the system retrieves the full bundle of five slots belonging to the most similar historical source prompt:
$$\tilde{x} = \arg\max_{x_j \in \mathcal{B}} \cos(e(x), e(x_j)), \quad M_x = \{M_s(x_j) : s \in \mathcal{S}, x_j = \tilde{x}\}$$
This bundle retrieval preserves complete contextual coherence and prevents semantic contamination across disparate tasks.

**4. Privileged Teacher-Guided On-Policy Visual Experience Self-Distillation: Dense Token-Level Supervision**

During self-evolution optimization, the student agent receives the regular inference context $c(x)$, while the privileged teacher branch receives the context patched with the retrieved visual experience bundle $c_E(x) = \operatorname{Patch}(c(x), M_x)$. Crucially, the teacher does not generate independent rollouts; it rescores the exact tokens sampled by the student under its privileged view, keeping inference identical while injecting dense supervision during training. Building on an importance-weighted sampled-token reverse-KL formulation, the experience-conditioned self-distillation loss (SDL) is defined as:
$$\ell_{i,t} = \log p_{i,t} - \log q_{i,t}, \quad k_3(\ell_{i,t}) = \exp(-\ell_{i,t}) - 1 + \ell_{i,t}$$
$$\mathcal{L}_{\mathrm{SDL}} = \frac{1}{\sum_{i,t} m^E_{i,t}} \sum_{i,t} m^E_{i,t} \min\left( \rho^{\mathrm{on}}_{i,t} k_3(\ell_{i,t}), c_{\mathrm{tok}} \right)$$
where $p_{i,t} = \pi_\theta^S(y_{i,t} \mid h_{i,t})$, $q_{i,t} = \operatorname{sg}[\pi_\theta^E(y_{i,t} \mid \tilde{h}_{i,t})]$, and $\rho^{\mathrm{on}}_{i,t}$ is the clipped on-policy importance ratio. The mask $m^E_{i,t}$ filters for tokens in the top 10% of $|\log \pi_\theta^E - \log \pi_\theta^S|$, concentrating the distillation gradient precisely where privileged visual experience strongly corrects or reinforces the student's pivotal tool calls and program specifications.

### Loss & Training
GenEvolve employs a two-stage training strategy:
1. **SFT Cold Start**: Supervised fine-tuning on 8,800 curated multi-turn trajectories from GenEvolve-Data to warm up the base multimodal model (Qwen3-VL-8B-Instruct). The vision encoder is kept frozen, optimizing language policy parameters on assistant tokens via autoregressive cross-entropy loss $\mathcal{L}_{\mathrm{SFT}}$.
2. **Closed-Loop Self-Evolution (GRPO + SDL)**: On the self-evolution split, the agent generates $K=6$ rollouts per prompt and optimizes a unified objective:
$$\mathcal{L}_{\mathrm{GenEvolve}} = \mathcal{L}_{\mathrm{GRPO}} + \lambda_{\mathrm{SDL}} \mathcal{L}_{\mathrm{SDL}}$$
where $\mathcal{L}_{\mathrm{GRPO}}$ provides trajectory-level reward maximization over the clipped surrogate advantage, and $\mathcal{L}_{\mathrm{SDL}}$ provides dense token-level correction from privileged visual experience.

## Key Experimental Results

### Main Results
On GenEvolve-Bench (comprising Knowledge-Anchored and Quality-Anchored tracks evaluated under KScore), GenEvolve demonstrates clear advantages over standalone generators and agentic baselines:

| Method / Framework | Generator | Faithfulness | Visual Correctness | Text Accuracy | Aesthetics | KScore (All) | Knowledge-Anchored | Quality-Anchored |
|---|---|---|---|---|---|---|---|---|
| SD-3.5-Large | SD-3.5 | 0.1456 | 0.0135 | 0.3872 | 0.4865 | 0.2235 | 0.1943 | 0.2612 |
| FLUX.1-dev | FLUX.1 | 0.1574 | 0.0059 | 0.4150 | 0.5556 | 0.2396 | 0.2097 | 0.2784 |
| Qwen-Image | Qwen-Image | 0.3729 | 0.0623 | 0.4226 | 0.6751 | 0.2987 | 0.2384 | 0.3768 |
| Nano Banana Pro | Nano Banana Pro | 0.7761 | 0.2837 | 0.6178 | 0.9158 | 0.5298 | 0.5160 | 0.5477 |
| Gen-Searcher 8B | Qwen-Image-Edit | 0.5284 | 0.1050 | 0.4768 | 0.6377 | 0.3493 | 0.3293 | 0.3745 |
| **GenEvolve (Open Generator)** | Qwen-Image-Edit | 0.5303 | **0.1338** | 0.4907 | 0.6347 | **0.3663** | **0.3410** | **0.3990** |
| Gen-Searcher 8B | Nano Banana Pro | 0.7465 | 0.3378 | 0.6198 | 0.9036 | 0.5481 | 0.5472 | 0.5492 |
| **GenEvolve (Strong Generator)** | Nano Banana Pro | **0.7970** | **0.3832** | **0.6218** | **0.9222** | **0.5739** | **0.5669** | **0.5830** |

On the external knowledge-intensive benchmark WISE across six domains (scored via WiScore with GPT-4o judge):

| Method Category | Model | Cultural | Time | Space | Biology | Physics | Chemistry | WiScore (Overall) |
|---|---|---|---|---|---|---|---|---|
| Direct Generator | FLUX.1-dev | 0.48 | 0.58 | 0.62 | 0.42 | 0.51 | 0.35 | 0.50 |
| Direct Generator | Qwen-Image | 0.62 | 0.63 | 0.77 | 0.57 | 0.75 | 0.40 | 0.62 |
| Direct Generator | GPT-4o (2025) | 0.81 | 0.71 | 0.89 | 0.83 | 0.79 | 0.74 | 0.80 |
| Agentic Workflow | GenAgent | 0.78 | 0.67 | 0.78 | 0.72 | 0.77 | 0.55 | 0.72 |
| Agentic Workflow | Gen-Searcher 8B | 0.80 | 0.71 | 0.82 | 0.76 | 0.74 | 0.75 | 0.77 |
| Agentic Workflow | Mind-Brush | 0.83 | 0.69 | 0.84 | 0.71 | 0.85 | 0.68 | 0.78 |
| **Ours** | **GenEvolve + Qwen-Edit** | **0.84** | **0.74** | **0.87** | **0.83** | **0.81** | **0.83** | **0.82** |

### Ablation Study
A component ablation on GenEvolve-Bench highlights the cumulative contributions of each learning stage (all variants paired with Qwen-Image-Edit, except the raw generator baseline):

| Variant Configuration | KScore (All) | Faithfulness | Visual Correctness | Text Accuracy | Aesthetics | Knowledge-Anchored | Quality-Anchored |
|---|---|---|---|---|---|---|---|
| Direct Qwen-Image Generator | 0.2987 | 0.3729 | 0.0623 | 0.4226 | 0.6751 | 0.2384 | 0.3768 |
| Untuned Qwen3-VL Workflow | 0.3317 | 0.4781 | 0.1061 | 0.4571 | 0.5867 | 0.3109 | 0.3587 |
| SFT Cold Start Only | 0.3480 | 0.4791 | 0.1121 | 0.4934 | 0.5785 | 0.3303 | 0.3709 |
| SFT + GRPO (w/o Visual Experience) | 0.3548 | 0.5027 | 0.1138 | 0.4926 | 0.6197 | 0.3277 | 0.3898 |
| **Full GenEvolve (SFT + GRPO + SDL)** | **0.3663** | **0.5303** | **0.1338** | **0.4907** | **0.6347** | **0.3410** | **0.3990** |

### Key Findings
- **Scalar RL exhibits credit assignment bottlenecks**: Optimizing solely with scalar GRPO after SFT improves KScore marginally from 0.3480 to 0.3548. Scalar feedback rewards the completed trajectory as a whole, lacking the granularity needed to reinforce early tool-calling and reference-selection steps.
- **Visual experience distillation delivers critical gains**: Incorporating token-level SDL with structured visual experience increases KScore to 0.3663, boosting visual correctness from 0.1138 to 0.1338 (+17.6%). This confirms that contrastive experience distillation provides fine-grained, causal guidance absent in scalar rewards.
- **Robust transfer across downstream generators**: Orchestration policies learned alongside an open-source lightweight generator transfer directly to proprietary foundation generators (e.g., Nano Banana Pro), pushing KScore to 0.5739 and outperforming both unguided base models and prior agent frameworks.

## Highlights & Insights
- **Pairwise Contrast Distillation for Visual Problem Solving**: Moving beyond scalar rewards, GenEvolve introduces structured five-slot visual experience extraction from best-worst trajectory pairs, converting visual trial-and-error into actionable lessons across search, knowledge activation, and constraint binding.
- **Zero-Inference Overhead via Privileged Asymmetric Distillation**: By conditioning only the teacher branch on retrieved visual experience during training and rescoring student-generated tokens, the deployed student model retains a lean inference context with no added latency, while benefiting from dense teacher guidance.
- **Ordinal Reference Grounding**: Replacing fragile raw URLs or image IDs with ordinal reference phrases (e.g., "the first reference image") enables generator-agnostic prompt-reference programs that reliably bridge multimodal agent policies and downstream visual engines.

## Limitations & Future Work
- **Reliance on Multimodal Teacher Capabilities**: Extracting high-fidelity five-slot visual experience depends heavily on advanced frontier vision-language models (e.g., Gemini 3 Pro, Seed2.0). Imperfect judgments on subtle geometric, lighting, or compositional details may introduce noisy experience slots.
- **Multi-Turn Rollout Latency**: Sequential tool execution across external text and image search introduces non-trivial inference latency, posing challenges for real-time interactive generation pipelines.
- **Future Directions**: Exploring dynamic early-stopping criteria to bypass tool calls on simpler requests, and investigating persistent parametric memory mechanisms for visual experience accumulation.

## Related Work & Insights
- **vs. Gen-Searcher**: Gen-Searcher reinforces web search actions via image-side scalar rewards; GenEvolve expands internal generation knowledge into invokable skill modules and extracts structured visual experience from trajectory contrasts for token-level self-distillation.
- **vs. Maestro & GenAgent**: Multi-agent reflection frameworks rely on multi-round black-box verifiers at test time; GenEvolve internalizes tool planning, reference selection, and program synthesis directly into a single multimodal policy through two-stage training, eliminating multi-agent inference communication overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates visual experience distillation from paired generation trajectories, addressing credit assignment in agentic generation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across GenEvolve-Bench and external WISE benchmarks, accompanied by rigorous ablations and token-level case analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear conceptual motivation, and detailed pipeline schematics.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, generalizable paradigm for co-evolving multimodal LLM agents with downstream diffusion and autoregressive generators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] OctoT2I: A Self-Evolving Agentic Text-to-Image Router](../../CVPR2026/image_generation/octot2i_a_self-evolving_agentic_text-to-image_router.md)
- [\[NeurIPS 2026\] Generation Navigator: A State-Aware Agentic Framework for Image Generation](https://en.papernotes.org/NeurIPS2026/image_generation/generation_navigator_a_state-aware_agentic_framework_for_image_generation/)
- [\[NeurIPS 2026\] D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models](d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus.md)
- [\[NeurIPS 2026\] SCALE: Improving Guidance-Free Visual Generation via Self-Contrastive Alignment for Likelihood Estimation](https://en.papernotes.org/NeurIPS2026/image_generation/scale_improving_guidance-free_visual_generation_via_self-contrastive_alignment_f/)
- [\[CVPR 2025\] Diffusion Self-Distillation for Zero-Shot Customized Image Generation](../../CVPR2025/image_generation/diffusion_self-distillation_for_zero-shot_customized_image_generation.md)

</div>

<!-- RELATED:END -->
