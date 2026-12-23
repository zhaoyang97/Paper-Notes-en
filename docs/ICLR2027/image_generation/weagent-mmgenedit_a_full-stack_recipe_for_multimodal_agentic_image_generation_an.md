---
title: >-
  [Paper Note] WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing
description: >-
  [ICLR 2027][Image Generation][Agentic Image Generation] Full-stack runtime, three-layer checklist data/benchmark, and two-sided SFT+RL post-training enabling a 30B-A3B policy to approach a 1T-parameter agent on knowledge-intensive generation and multi-image editing.
tags:
  - ICLR 2027
  - Image Generation
  - Agentic Image Generation
  - Multi-Image Editing
  - Reinforcement Learning
date: 2026-12-19
content_hash: cd766c7ae01d09b1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an/) for clean math rendering, diagrams, and cross-venue search.

# WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing

**Conference**: ICLR 2027  
**arXiv**: [2609.05171](https://arxiv.org/abs/2609.05171)  
**OpenReview**: [https://openreview.net/forum?id=m3CQsWsbtX](https://openreview.net/forum?id=m3CQsWsbtX)  
**Paper**: [Project Page](https://huizhang0812.github.io/WeAgent-MMGenEdit/)  
**Area**: Image Generation  
**Keywords**: Agentic Image Generation, Multi-Image Editing, Knowledge-Intensive Generation, Reinforcement Learning Post-Training, Rendered Carrier  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an/](https://en.papernotes.org/ICLR2027/image_generation/weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an/)  

## TL;DR
This paper introduces WeAgent-MMGenEdit, a full-stack recipe for multimodal knowledge-intensive image generation and editing combining a unified retrieve-verify-integrate-deliver runtime (WeAgent-Harness), a three-layer checklist data and evaluation pipeline, and two-sided SFT+RL post-training for both the agent policy and the image backend, enabling a 30B-total/3B-active policy to outperform similarly sized models and approach a 1T-parameter agent on WeBench-MMGenEdit (64.31/62.52 vs. 65.73/65.50).

## Background & Motivation
Modern diffusion and multimodal image models such as GPT-Image-2, Gemini-3.1-Image, and FLUX2 follow complex instructions and render legible text reliably when all necessary content is supplied in the prompt or reference images. Once a request depends on external world knowledge—such as updating an infographic with newly released financial results, reconstructing a recent tournament bracket, or editing a scene to depict the authentic appearance of a specific person, product, or landmark—closed-book models suffer from severe factual hallucinations due to training cutoffs and sparse long-tail parametric memory. Reason-then-generate pipelines that use a vision-language model (VLM) to enrich prompts can reorganize parametric knowledge, yet still cannot recover missing up-to-date facts or unseen visual appearances.

Agentic image generation and editing frameworks (such as Mind Brush, GenSearcher, and GenEvolve) attempt to overcome closed-book limits by equipping a policy model with web and image search tools. However, retrieval alone leaves three core failure modes unresolved: insufficient visual verification, where candidate images are picked from titles, captions, or top-ranked URLs without pixel-level inspection; overloaded policy models, where a single model must both plan multi-hop retrieval and carry an ever-growing context of retrieved passages and pixels, diluting attention and conflating facts; and weak cross-modal binding, where retrieved text and reference images are handed to the generator as loose attachments, leaving entity-attribute-layout associations implicit for dense layouts like infographics or brackets. Existing benchmarks also skew heavily toward text-to-image generation and largely neglect knowledge-intensive editing with multiple user-provided images.

Addressing these bottlenecks requires coordinated design across the execution runtime, verifiable data and benchmarks, and post-training on both the agent and generator sides. **Core idea: build WeAgent-Harness, a persistent multimodal runtime that explicitly verifies retrieved visual evidence and compiles verified facts and references via code into a dense rendered carrier with explicit entity-attribute-layout bindings, paired with three-layer checklist-grounded GSPO reinforcement learning on the agent side and heterogeneous multi-reference Diffusion-NFT reinforcement learning on the image backend.**

## Method

### Overall Architecture
WeAgent-MMGenEdit centers on a unified runtime, **WeAgent-Harness**, that structures knowledge-intensive generation and editing into a four-stage retrieve-verify-integrate-deliver loop. Given a user prompt and optional multi-image inputs, the policy executes a turn-by-turn think-act-observe protocol with one tool call per turn: search tools populate a persistent evidence workspace, an isolated visual analyzer verifies candidate pixels on demand, a code sandbox renders verified text and images into a structured visual carrier, and a unified image-generation interface delivers the final output. A shared three-layer checklist specification (agentic chain, generation input, and output image) drives both bilingual dataset/benchmark construction and two-sided post-training for the agent policy and image editing model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    U["User Request + Optional Multi-Image Inputs"] --> H1
    subgraph H1["WeAgent-Harness: Retrieve-Verify-Integrate-Deliver Runtime"]
        direction TB
        R["Retrieval Tools<br/>Web/Image Search + Persistent Evidence Store"] --> V["Vision_Analyze<br/>Isolated VLM Pixel-Level Parallel Verification"]
        V --> I["Execute_Code<br/>HTML Layout Compiled into Dense Rendered Carrier"]
        I --> D["Image_Generation<br/>Unified Generation / Multi-Reference Editing"]
    end
    H1 --> DATA["Three-Layer Checklist Data & Eval Pipeline<br/>WeDataset (23K SFT / 14.7K RL) & WeBench (300 Cases)"]
    DATA -->|Process + Input Checklist Reward| AP["Two-Stage Agent Post-Training<br/>Trajectory SFT + Backend-Decoupled Async GSPO RL"]
    DATA -->|Terminal Multi-Ref Call Distillation| IP["Two-Stage Image Backend Post-Training<br/>Heterogeneous Multi-Ref LoRA SFT + 5D Reward Diffusion-NFT RL"]
    AP --> OUT["Interleaved Multimodal Final Response"]
    IP --> OUT
```

### Key Designs

**1. WeAgent-Harness: A Retrieve-Verify-Integrate-Deliver Multimodal Runtime**

To eliminate context overload, unverified visual selection, and loose cross-modal handoffs, WeAgent-Harness manages multimodal evidence by reference rather than stuffing raw pixels into the policy context. Every user image, retrieved candidate, code-rendered draft, and generated image is stored in a per-trajectory persistent evidence store under a stable provenance-tracked identifier, decoupling the size of the evidence pool from the policy's context window. Each turn enforces one reasoning step followed by one tool call or terminal answer, progressively restricting actions near the turn/tool budget to guarantee valid termination; identical runtime semantics are shared between deployment and reinforcement-learning (RL) rollout to prevent train-test protocol mismatch.

Seven tools implement the four stages. Retrieval provides `Web_Search`, `Web_Extract`, `Search_for_Image`, and reverse-image `Search_by_Image` to assemble broad textual and visual candidates in the store. Verification exposes `Vision_Analyze`, backed by a separately deployed VLM instance that inspects registered images in parallel via focused question-answer queries without consuming the main policy's context or reasoning budget. Integration provides a persistent sandbox `Execute_Code`, which typically compiles verified facts and images into an HTML layout and renders it into a dense **rendered carrier** image that encodes entity-attribute-layout bindings directly in pixels. Delivery abstracts backend differences through `Image_Generation`, performing generation without references and multi-reference editing when one or more references are supplied.

**2. Three-Layer Checklist Data & Evaluation Pipeline: Multi-Hop Task Synthesis and Error Isolation**

Evaluating only final images conflates agent retrieval failures with generator rendering errors. The authors first construct a bilingual multimodal knowledge graph from aligned English and Chinese encyclopedic snapshots and a structured knowledge base, comprising 346K concept nodes across 23 first-level categories, 1.48M typed edges over 38 relation types, and 326K nodes with lead images, stratified in a 60/30/10 mixture of mainstream, medium-frequency, and long-tail entities. Tasks are synthesized via two complementary routes—high-yield single-page tasks and $k$-hop cross-entity subgraph tasks—where a Task VLM jointly generates the user request, retrieval DAG, ground-truth evidence, and three layers of verifiable checklists covering the **agentic chain**, **generation input**, and **output image**.

Synthesized tasks are executed in WeAgent-Harness by an expert policy (15-turn/15-tool budget) and scored on a 0–10 scale by three strictly isolated VLM judges. Trajectories passing all three quality gates form the SFT pool (~23K trajectories), whereas structurally valid trajectories failing one or more gates are tagged by failure mode (textual knowledge, visual knowledge, joint grounding, or synthesis) and routed into the RL pool (~14.7K tasks), concentrating RL on cases where the expert policy still has headroom. Using the same three-layer protocol with deduplication and human auditing on held-out tasks, the authors release **WeBench-MMGenEdit** (300 cases: 150 generation / 150 editing, 150 English / 150 Chinese), in which 94% of cases require at least five retrieval hops, 84.0% include a hidden ground-truth visual reference visible only to the evaluator, and 69.3% of editing cases supply 2–4 user input images. Image-level weighted averages are defined as:

$$\text{W\_Avg}^{\mathrm{gen}} = 0.20\,\text{IA} + 0.35\,\text{TKA} + 0.35\,\text{VKA} + 0.10\,\text{VQ}$$

$$\text{W\_Avg}^{\mathrm{edit}} = 0.20\,\text{IA} + 0.30\,\text{TKA} + 0.30\,\text{VKA} + 0.10\,\text{CP} + 0.10\,\text{VQ}$$

where IA, TKA, VKA, CP, and VQ denote instruction adherence, textual-knowledge accuracy, visual-knowledge accuracy, content preservation (editing only), and visual quality.

**3. Two-Stage Agent Post-Training: Trajectory SFT and Backend-Decoupled Async GSPO RL**

General-purpose VLMs are not naturally aligned with long-horizon retrieve-verify-integrate tool use. Stage I applies supervised fine-tuning (SFT) over ~23K complete interleaved reasoning-action-observation trajectories, masking all environment observations and harness messages so next-token loss applies strictly to policy-generated reasoning, tool calls/arguments, and final replies.

Because imitation alone cannot directly optimize retrieval accuracy, pixel verification, or prompt completeness, Stage II optimizes the policy with **GSPO** (Group Sequence Policy Optimization) using sequence-level importance ratios over 8 rollouts per prompt and a checklist-grounded composite reward:

$$R = 0.80\,S_{\mathrm{input}} + 0.10\,S_{\mathrm{agentic}} + 0.05\,S_{\mathrm{relative}} + 0.05\,S_{\mathrm{protocol}}$$

Here $S_{\mathrm{input}}$ scores the sufficiency of the final prompt and selected references via an isolated judge, $S_{\mathrm{agentic}}$ averages per-item process scores weighted over action (0.25), evidence (0.30), and resolution (0.45), $S_{\mathrm{relative}}$ anchors quality against the expert input, and $S_{\mathrm{protocol}}$ rewards valid completion. Three systems designs make live web-tool RL stable and efficient: **failure-aware group normalization** excludes infrastructure failures (tool timeouts, context exhaustion, judge errors) from both gradients and within-group mean/std statistics; **backend-decoupled RL** returns a placeholder image observation during rollout and grades $(p_{\mathrm{gen}}, \mathcal{I}_{\mathrm{ref}})$ directly, cutting cost and preventing coupling to one generator's quirks; and a Relax-based **fully asynchronous architecture** overlaps rollout, reward grading, and actor updates with bounded staleness $s \le 1$.

**4. Two-Stage Image Backend Post-Training: Heterogeneous Multi-Reference LoRA SFT and 5D Diffusion-NFT RL**

Even with a well-grounded prompt and references, standard image editors struggle when conditioned on heterogeneous multi-reference inputs—such as a wide HTML rendered carrier paired with portrait identity references and user canvases—often distorting fine text or losing layout fidelity. The authors distill editing data directly from terminal `Image_Generation` calls in agentic trajectories: any call containing at least one reference (including nominal generation tasks conditioned on retrieved images or a rendered carrier) becomes a multi-reference editing sample, yielding 50K SFT and 15K RL examples balanced across 1–5 references.

Stage I (**WeEdit-M-SFT**) freezes the VAE, VLM encoder, and base DiT weights while training rank-256 LoRA adapters. Each reference receives an independent VAE resolution bucket and preserves its aspect ratio on the VLM path rather than being warped to a shared canvas; target and ordered reference latents are concatenated into $[\mathbf{Z}_y; \mathbf{Z}_{x_1}; \ldots; \mathbf{Z}_{x_n}]$ with per-segment shape metadata, and rectified flow velocity-matching loss is applied solely to target tokens. Stage II (**WeEdit-M-RL**) applies **Diffusion-NFT** by sampling $K=12$ candidates per condition and scoring each independently along five dimensions—instruction accuracy (0.25), text accuracy (0.35), preservation (0.10), aesthetics (0.15), and relative quality (0.15)—using continuous expected scores derived from the VLM judge's 0–9 token log-probabilities. Clipped group-relative advantages map to soft preferences $r \in [0, 1]$ that blend implicit positive and negative velocity branches without backpropagating through sampling steps, regularized in prediction space toward frozen WeEdit-M-SFT to prevent drift.

### Loss & Training
- **Agent Side (initialized from Qwen3-VL-30B-A3B)**: SFT trains for 1 epoch on ~23K expert trajectories (global batch 32, max context 49,152 tokens, Adam, lr $1\times 10^{-5}$, 3% warmup + cosine decay). RL uses GSPO on ~14.7K tasks (64 prompts $\times$ 8 trajectories, 32,768-token context, max 15 turns / 15 tool calls, temperature 1.0, top-$p$ 0.95, constant lr $5\times 10^{-7}$, asymmetric clipping $\epsilon_{\mathrm{low}}=0.20, \epsilon_{\mathrm{high}}=0.28$). Training rewards use Kimi-K2.6 as the VLM judge; all benchmark evaluations use GPT-5.5.
- **Image Side (initialized from Qwen-Image-Edit-2509)**: Both SFT (50K samples) and RL (hard subset of 15K candidates) train rank-256 LoRA adapters with lr $5\times 10^{-5}$, gradient clipping 1.0, and 1–5 reference images; RL samples $K=12$ candidates per condition with advantage clipping $C=5$.

## Key Experimental Results

### Main Results

Table 1: Core image output performance on WeBench-MMGenEdit (300 bilingual generation and multi-image editing cases; TKA/VKA denote textual and visual knowledge accuracy, W_Avg denotes weighted average):

| Model / System | Policy Model | Image Backend | Gen TKA | Gen VKA | Gen W_Avg | Edit TKA | Edit VKA | Edit W_Avg |
|---|---|---|---|---|---|---|---|---|
| GPT-Image-2 (Direct) | N/A | GPT-Image-2 | 33.83 | 42.18 | 48.79 | 23.67 | 47.95 | 48.99 |
| Gemini3.1-Flash (Direct) | N/A | Gemini3.1-Flash | 46.50 | 45.70 | 55.12 | 31.49 | 54.60 | 51.79 |
| Qwen-Image (Direct) | N/A | Qwen-Image | 3.25 | 21.60 | 21.25 | 1.57 | 24.39 | 24.74 |
| Reason + GPT-Image-2 | Kimi-K2.6 | GPT-Image-2 | 38.35 | 42.43 | 51.28 | 23.79 | 50.33 | 50.13 |
| Mind Brush | GPT-5.1 | Qwen-Image | 7.99 | 29.10 | 25.35 | 3.58 | 23.11 | 24.64 |
| GenSearcher | GenSearcher-8B | Qwen-Image | 13.51 | 32.64 | 29.20 | 2.22 | 22.61 | 23.38 |
| GenEvolve | GenEvolve-8B | Qwen-Image | 19.91 | 33.83 | 32.63 | 10.03 | 20.79 | 24.93 |
| Kimi-K2.6 + GPT-Image-2 (WeHarness) | Kimi-K2.6 (1T-A32B) | GPT-Image-2 | 58.93 | 56.86 | 65.73 | 50.48 | 68.78 | 65.50 |
| Qwen-3.8 + GPT-Image-2 (WeHarness) | Qwen-3.8 (27B) | GPT-Image-2 | 57.71 | 54.86 | 62.81 | 47.63 | 56.28 | 60.79 |
| Baseline 1 (Untrained Policy) | Qwen3-VL (30B-A3B) | GPT-Image-2 | 38.82 | 45.67 | 51.86 | 24.53 | 48.01 | 45.80 |
| **WeAgent-SFT + GPT-Image-2** | **WeAgent-SFT (30B-A3B)** | GPT-Image-2 | 54.41 | 53.20 | 60.83 | 42.66 | 57.71 | 58.56 |
| **WeAgent-RL + GPT-Image-2** | **WeAgent-RL (30B-A3B)** | GPT-Image-2 | **59.64** | **56.87** | **64.31** | **48.25** | **62.96** | **62.52** |
| Baseline 3 (Open-Source Untrained) | Qwen3-VL (30B-A3B) | Qwen-Image | 14.66 | 27.57 | 28.34 | 11.08 | 25.05 | 29.42 |
| **WeAgent-RL + Qwen-Image** | **WeAgent-RL (30B-A3B)** | Qwen-Image | 23.23 | 29.03 | 33.54 | 22.39 | 40.53 | 38.50 |
| **WeAgent-RL + WeEdit-M-SFT** | **WeAgent-RL (30B-A3B)** | **WeEdit-M-SFT** | 27.24 | 35.41 | 38.65 | 31.92 | 47.78 | 46.24 |
| **WeAgent-RL + WeEdit-M-RL** | **WeAgent-RL (30B-A3B)** | **WeEdit-M-RL** | **39.13** | **43.47** | **47.39** | **37.03** | **47.27** | **49.98** |

On external public benchmarks, WeAgent-MMGenEdit achieves the highest overall scores among all evaluated agentic baselines: **36.35** overall on **KnowGen** (vs. 31.52 for Gen-Searcher, 26.74 for GenEvolve, and 22.65 for MindBrush) and **0.39** overall success rate on **Mind-Bench** (vs. 0.33 for GenEvolve and 0.31 for GenSearcher and Mind-Brush), including 0.70 on World Knowledge.

### Ablation Study

Table 2: Ablation of WeAgent-Harness components and agent post-training stages (fixed Qwen3-VL-30B-A3B policy and GPT-Image-2 backend; metric is W_Avg):

| Config | Gen W_Avg | Edit W_Avg | Note |
|---|---|---|---|
| Search Tools only | 47.22 | 42.14 | No explicit visual verification or code integration |
| + Verify Tools (`Vision_Analyze`) | 49.03 | 43.30 | +1.81 gen / +1.16 edit |
| + Integrate Tools (`Execute_Code`) | 48.70 | 42.91 | +1.48 gen / +0.77 edit |
| Full WeAgent-Harness (untrained) | 51.86 | 45.80 | +4.64 / +3.66 over search-only; verification and integration are synergistic |
| + Agent SFT | 60.83 | 58.56 | +8.97 / +12.76 over untrained full harness |
| + Agent RL (w/o process reward) | 62.70 | 60.80 | +1.87 / +2.24 from outcome/input reward alone |
| **+ Agent RL (w/ process reward)** | **64.31** | **62.52** | Process reward adds a further +1.61 / +1.72 |

### Key Findings
- **Reasoning alone cannot replace retrieval, and the harness delivers the first major leap**: Fixing Kimi-K2.6 and GPT-Image-2, reason-then-generate barely moves generation VKA (42.18 to 42.43), whereas switching to WeAgent-Harness raises generation/editing W_Avg from 51.28/50.13 to 65.73/65.50, confirming that pixel-level verification and rendered carriers are essential for grounding external knowledge.
- **Post-training enables a 30B-A3B policy to approach a 1T-parameter agent**: With GPT-Image-2, WeAgent-RL reaches 64.31/62.52, surpassing similarly sized policies (Qwen-3.5/3.6/3.8) and closing within 1.42/2.98 points of 1T-parameter Kimi-K2.6 using roughly 3% of its total parameters—even beating Kimi-K2.6 on generation Prompt Avg (55.54 vs. 54.36).
- **Verification and integration act synergistically**: Adding either tool alone gains only 0.77–1.81 points, whereas enabling both yields +4.64/+3.66 over search-only, showing that verifying pixels before rendering avoids compiling noisy images into the carrier.
- **Two-sided post-training transfers across backends and compounds**: WeAgent-RL lifts untrained baselines by +12.45/+16.72 on GPT-Image-2, +8.87/+11.45 on Gemini3.1-Flash-Lite, and +5.20/+9.08 on Qwen-Image. Pairing WeAgent-RL with WeEdit-M-SFT and WeEdit-M-RL raises the fully open-source stack by +19.05 (generation) and +20.56 (editing) over the untrained Qwen3-VL + Qwen-Image baseline, even surpassing direct closed-source GPT-Image-2 on editing (49.98 vs. 48.99).

## Highlights & Insights
- **Code-rendered HTML carriers replace loose text-and-image handoffs**: Compiling verified facts and images into a structured draft image shifts entity-attribute-layout binding from error-prone diffusion attention to deterministic code rendering, sharply cutting factual and spatial errors on infographics, brackets, and multi-image comparisons.
- **Clean decoupling between agent RL and image-side post-training**: Agent RL avoids costly image synthesis by grading $(p_{\mathrm{gen}}, \mathcal{I}_{\mathrm{ref}})$ directly with placeholder observations, while image-side training distills terminal multi-reference calls (including nominal generation tasks with rendered carriers) into one unified multi-reference editing corpus.
- **Failure-aware group normalization transfers broadly to live-tool agent RL**: Masking tool timeouts, context overflows, and judge failures out of within-group normalization prevents infrastructure noise from distorting policy advantages, a practical safeguard for any GRPO/GSPO setup interacting with live external tools.

## Limitations & Future Work
- **Substantial gap remains between the open-source stack and top proprietary backends**: Even after two-sided post-training, the fully open-source WeAgent-RL + WeEdit-M-RL reaches 47.39/49.98 W_Avg on WeBench-MMGenEdit compared with 64.31/62.52 using GPT-Image-2 and 74.06/73.55 using Opus-5 + GPT-Image-2, pointing to remaining bottlenecks in dense small-text rendering and visual fidelity of open-source editors.
- **Dependence on large VLM judges and unquantified latency/cost**: Data routing, RL rewards (Kimi-K2.6), and benchmark scoring (GPT-5.5) rely on strong VLM judges that may carry systematic bias; moreover, up to 15 web-interaction turns plus separate `Vision_Analyze` and code rendering incur significant latency and API cost that the paper does not quantify against direct baselines.
- **Generality boundary of HTML rendered carriers**: HTML carriers excel on structured graphics such as infographics, scoreboards, and comparison cards, but rigid layout priors may constrain photorealistic scenes or free-form artistic composition; future work could learn when to invoke code rendering adaptively and explore lighter local visual verifiers.

## Related Work & Insights
- **vs. GenSearcher / GenEvolve / Mind Brush**: Prior open-source agentic generators focus primarily on search-augmented text-to-image synthesis without isolated pixel-level verification or structured rendered carriers, delivering minimal gains on multi-image editing over stock Qwen-Image (23–25 Edit W_Avg). WeAgent-MMGenEdit unifies generation and multi-reference editing under one persistent harness with two-sided post-training, outperforming them across both WeBench-MMGenEdit and public benchmarks.
- **vs. CoCo (Code as CoT) and code-assisted generation**: Earlier code-for-generation methods use code sketches to preview layouts or rare concepts without embedding them in a full open-web retrieval-and-verification loop or post-training an image editor for heterogeneous multi-reference inputs. This paper connects open-web evidence acquisition, code-rendered carriers, and multi-reference diffusion post-training end to end.
- **vs. UniWorld-v2 / Diffusion-NFT image editing RL**: Building on Diffusion-NFT's forward flow-matching preference optimization, WeEdit-M-RL adapts the pipeline specifically to agentic multi-reference outputs via independent per-reference VAE resolution buckets and a five-dimensional continuous log-probability reward emphasizing text accuracy (0.35 weight).

## Rating
- Novelty: ⭐⭐⭐⭐☆ High systems integration across runtime, rendered carriers, three-layer checklist routing, and two-sided post-training, though individual components build on established paradigms.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across a human-audited bilingual multi-image benchmark, KnowGen, Mind-Bench, three image backends, three-level process/prompt/image metrics, and clean ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, coherent architecture-to-design exposition, and transparent reporting of formulas, datasets, and hyperparameters.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, reproducible full-stack blueprint for knowledge-intensive image generation and editing, with directly reusable ideas in backend-decoupled RL, failure-aware normalization, and code-rendered carriers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Getting Space Right: Agentic Rewards for Image Generation](getting_space_right_agentic_rewards_for_image_generation.md)
- [\[ICLR 2027\] A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing](a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e.md)
- [\[NeurIPS 2026\] Gen-Searcher: Reinforcing Agentic Search for Image Generation](../../NeurIPS2026/image_generation/gen-searcher_reinforcing_agentic_search_for_image_generation.md)
- [\[CVPR 2026\] Agentic Retoucher for Text-To-Image Generation](../../CVPR2026/image_generation/agentic_retoucher_for_texttoimage_generation.md)
- [\[ICLR 2027\] VibeEdit: Image Editing with Canvas Instructions](vibeedit_image_editing_with_canvas_instructions.md)

</div>

<!-- RELATED:END -->
