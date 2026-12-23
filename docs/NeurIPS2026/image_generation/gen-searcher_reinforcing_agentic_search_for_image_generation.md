---
title: >-
  [Paper Note] Gen-Searcher: Reinforcing Agentic Search for Image Generation
description: >-
  [NeurIPS 2026][image_generation][Agentic RL] Introduces Gen-Searcher, the first multimodal deep search agent trained via agentic RL for knowledge-intensive image generation, using dual-reward GRPO on curated SFT-10k and RL-6k datasets to boost Qwen-Image by 16.54 points on KnowGen.
tags:
  - Image Generation
  - image_generation
  - LLM Agent
  - Reinforcement Learning
  - GRPO
  - Multimodal Retrieval
  - Knowledge-Intensive Generation
date: 2026-10-28
content_hash: 9bd1372c24b06a3d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/gen-searcher_reinforcing_agentic_search_for_image_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/gen-searcher_reinforcing_agentic_search_for_image_generation/) for clean math rendering, diagrams, and cross-venue search.

# Gen-Searcher: Reinforcing Agentic Search for Image Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28767](https://arxiv.org/abs/2603.28767)  
**Paper**: [https://arxiv.org/abs/2603.28767](https://arxiv.org/abs/2603.28767) [https://openreview.net/forum?id=M0ZcmOLHIp](https://openreview.net/forum?id=M0ZcmOLHIp)  
**Code**: [https://gen-searcher.vercel.app/](https://gen-searcher.vercel.app/)  
**Area**: Image Generation  
**Keywords**: Image Generation, Multimodal Agent, Agentic Reinforcement Learning, GRPO, Knowledge Retrieval Augmentation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/gen-searcher_reinforcing_agentic_search_for_image_generation/](https://en.papernotes.org/NeurIPS2026/image_generation/gen-searcher_reinforcing_agentic_search_for_image_generation/)  

## TL;DR
Presents Gen-Searcher as the first multimodal deep search agent trained via agentic reinforcement learning for knowledge-intensive image generation, introducing a dedicated data curation pipeline, the KnowGen benchmark, and a dual-reward GRPO objective combining text and image feedback to improve Qwen-Image by 16.54 points on KnowGen.

## Background & Motivation
Recent text-to-image (T2I) diffusion and flow-matching models demonstrate remarkable capabilities in synthesizing photorealistic images with intricate aesthetics. However, modern generation systems remain fundamentally constrained by the frozen parametric knowledge acquired during pretraining. When prompted with knowledge-intensive scenarios or queries requiring up-to-date real-world information—such as niche architectural landmarks, newly unveiled consumer electronics, evolving public figures, or specific scientific entities—standard models inevitably suffer from severe visual hallucinations and misaligned attributes, failing to synthesize images that faithfully reflect external ground truth.

Existing approaches to addressing this knowledge deficit rely either on retrieval-augmented generation (RAG) or prompt-based search engine workflows. Conventional RAG frameworks depend on static offline databases with narrow coverage and stale data, while single-turn embedding-similarity matching cannot handle complex queries that demand multi-hop evidence aggregation across the open web. Conversely, training-free prompt-based workflows rely on rigid, hand-crafted heuristics that lack the cognitive flexibility to dynamically adapt multi-turn tool calling, iteratively refine search queries, or critically reason over conflicting evidence. Furthermore, proprietary models with built-in search capabilities, such as Nano Banana Pro, remain restricted to textual web search without visual reference retrieval, leaving fine-grained appearance details ungrounded.

To resolve these limitations, an autonomous agent must learn to actively perform multi-hop web search, webpage browsing, and visual evidence gathering, synthesizing the collected knowledge into structured, grounded inputs that downstream image generators can execute faithfully. **Core idea: train Gen-Searcher, the first multimodal deep search agent for knowledge-intensive image generation, using agentic reinforcement learning (GRPO) with a dual-reward mechanism combining textual information sufficiency and end-to-end visual synthesis quality.**

## Method

### Overall Architecture
Gen-Searcher operates as an autonomous interactive agent coupled with downstream image synthesis backbones. Initialized from Qwen3-VL-8B-Instruct, the agent is equipped with three tools: web text search (`search`), visual reference retrieval (`image_search`), and long-page comprehension (`browse`). Given a knowledge-intensive user prompt, Gen-Searcher executes a multi-step reasoning trajectory, recursively planning search actions, interpreting multimodal feedback, and outputting a grounded prompt along with curated visual references for downstream rendering by open-source generators (e.g., Qwen-Image) or proprietary models (e.g., Nano Banana Pro).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query: Knowledge-Intensive Prompt<br/>Requires multi-hop facts and visual entities"] --> B["Multi-Strategy Data Pipeline & Benchmark<br/>Gen-Searcher-SFT-10k / RL-6k and KnowGen"]
    B --> C["Multi-Turn Multimodal Tool-Use Loop<br/>Coordinates search / image_search / browse"]
    C --> D["Dual-Reward GRPO Policy Optimization<br/>Balances textual sufficiency R_text and visual K-Score R_image"]
    D --> E["Search-Grounded Condition & Multi-Model Transfer<br/>Outputs structured prompt and reference images"]
    E --> F["Downstream Generator Image Synthesis<br/>Supports Qwen-Image / Seedream 4.5 / Proprietary Models"]
```

The system is underpinned by three core design components: a dedicated multi-strategy data synthesis pipeline, an integrated multimodal tool-use loop, and a variance-mitigating dual-reward reinforcement learning formulation.

### Key Designs

**1. Multi-Strategy Data Pipeline & Benchmark: Overcoming Data Scarcity in Multimodal Search Trajectories**

Because paired datasets comprising search-intensive prompts, multi-turn tool trajectories, reference images, and ground-truth generations do not naturally exist, the authors construct an automated four-stage data curation pipeline. The pipeline first formulates search-intensive prompts via two complementary strategies: prompting Gemini 3 Pro across 20 specialized domains (including Anime, Architecture, Biology, Chemistry, Film, History, and Politics) to produce prompts requiring multi-hop web discovery, and transforming existing deep research question answering datasets into visual synthesis tasks to inject real-world general news scenarios. Next, Gemini 3 Pro interacts with web search tools to generate multi-turn reasoning trajectories, producing grounded prompts and reference images that are rendered into synthetic ground-truth images by Nano Banana Pro. After multi-dimensional filtering via Seed1.8 and heuristic rule checking, the pipeline produces Gen-Searcher-SFT-10k for supervised fine-tuning, Gen-Searcher-RL-6k for reinforcement learning, and a held-out, human-verified benchmark named KnowGen containing 630 evaluation samples.

**2. Multi-Turn Multimodal Tool-Use Loop: Enabling Closed-Loop Grounded Information Gathering**

Conventional RAG setups rely on single-step text retrieval, which fails to capture fine-grained visual appearances. Gen-Searcher integrates three complementary tool abstractions: `search` retrieves top-$k$ webpage URLs and concise snippets for factual validation, entity disambiguation, and chronological verification; `image_search` queries visual assets across the web to ground entity appearances, architectural layouts, and stylistic nuances; and `browse` leverages an auxiliary Qwen3-VL-30B-A3B-Instruct model to distill long-form web content when short snippets prove insufficient. Conditioning on accumulated interaction history, the agent iteratively evaluates whether to issue refined textual queries, inspect visual candidates, read in-depth webpage summaries, or terminate the interaction by compiling a structured, grounded prompt accompanied by selected reference image URLs.

**3. Dual-Reward GRPO Policy Optimization: Stabilizing RL Against Downstream Generator Stochasticity**

Directly applying reinforcement learning with pure image-based rewards introduces severe instability and high gradient variance because downstream open-source generators (e.g., Qwen-Image) exhibit stochastic sampling fluctuations and rendering limitations, frequently failing to produce quality images even when the retrieved evidence is fully correct. To stabilize policy learning, the authors propose a dual-reward formulation combining textual information quality and visual generation success:

$$R = (1 - \alpha) R_{\text{image}} + \alpha R_{\text{text}}$$

where $R_{\text{image}}$ corresponds to K-Score (evaluated by GPT-4.1 across faithfulness, visual correctness, text accuracy, and aesthetics), and $R_{\text{text}}$ is a five-scale text reward scored by GPT-4.1 that assesses whether the final grounded prompt contains complete, accurate, and generation-relevant knowledge. Setting $\alpha = 0.5$ strikes an optimal balance between informational completeness and practical generative efficacy. Optimization is performed via Group Relative Policy Optimization (GRPO), computing relative advantages over a group of sampled rollouts without an explicit critic network:

$$A_i = \frac{R_i - \mathrm{mean}(\{R_j\})}{\mathrm{std}(\{R_j\})}$$

This formulation eliminates critic parameter overhead while providing robust learning signals across long-horizon agentic rollouts.

### Loss & Training
Training proceeds in two stages. In Stage 1, supervised fine-tuning is conducted on Gen-Searcher-SFT-10k (learning rate $1\times 10^{-5}$, AdamW, batch size 8 on 8 NVIDIA H800 GPUs) to teach the base Qwen3-VL-8B-Instruct model tool parsing, multi-turn context tracking, and grounded prompt synthesis. In Stage 2, agentic RL is executed on Gen-Searcher-RL-6k using GRPO (learning rate $1\times 10^{-6}$, group size $G=6$, maximum interaction turns 10, max context 36K). Rollout image synthesis is powered by a dedicated cluster of 16 H800 GPUs hosting Qwen-Image-Edit-2509, with overlong and repetitive trajectories dynamically masked during optimization.

## Key Experimental Results

### Main Results
On the proposed KnowGen benchmark (evaluated using K-Score via GPT-4.1 across Science & Knowledge and Pop Culture & News subsets), Gen-Searcher is evaluated against leading proprietary and open-source models:

| Model / Framework | Science & Knowledge (K-Score) | Pop Culture & News (K-Score) | Overall K-Score | Visual Correctness (Overall) | Text Accuracy (Overall) |
|---|---|---|---|---|---|
| SD-3.5-Large | 12.53 | 12.53 | 12.53 | 5.33 | 2.03 |
| FLUX.1-dev | 10.71 | 10.71 | 10.71 | 2.64 | 0.75 |
| HunyuanImage-3.0 | 14.15 | 14.15 | 14.15 | 5.43 | 1.85 |
| Qwen-Image (Baseline) | 14.98 | 14.98 | 14.98 | 7.20 | 0.87 |
| Seedream 4.5 | 31.01 | 31.01 | 31.01 | 13.48 | 28.98 |
| GPT-Image-1.5 | 44.97 | 44.97 | 44.97 | 29.34 | 43.18 |
| Nano Banana Pro | 50.38 | 50.38 | 50.38 | 34.99 | 51.35 |
| **Gen-Searcher-8B + Qwen-Image** | **31.52** | **31.52** | **31.52 (+16.54)** | **26.09 (+18.89)** | **20.37 (+19.50)** |
| **Gen-Searcher-8B + Seedream 4.5** | **47.29** | **47.29** | **47.29 (+16.28)** | **37.70 (+24.22)** | **44.69 (+15.71)** |
| **Gen-Searcher-8B + Nano Banana Pro** | **53.30** | **53.30** | **53.30 (+2.92)** | **44.04 (+9.05)** | **50.81 (-0.54)** |

On the external WISE world-knowledge benchmark, Gen-Searcher + Qwen-Image achieves an overall score of **0.77**, substantially outperforming vanilla Qwen-Image (0.62) by 0.15 points, with notable gains in Chemistry (0.40 to 0.75) and Cultural domains.

### Ablation Study
The impact of each algorithmic component is ablated on the KnowGen benchmark:

| Config | KnowGen Overall K-Score | Note |
|---|---|---|
| Qwen-Image (Vanilla) | 14.98 | Direct generation from original prompt without search |
| Qwen-Image + Workflow | 22.91 | Training-free prompt-engineered search workflow |
| Qwen-Image + Gen-Searcher-SFT | 28.15 | Supervised fine-tuning only on SFT-10k |
| Qwen-Image + Gen-Searcher w/o $R_{\text{text}}$ | 29.59 | Agentic RL with image reward only ($R_{\text{image}}$) |
| Qwen-Image + Gen-Searcher w/o $R_{\text{image}}$ | 29.36 | Agentic RL with text reward only ($R_{\text{text}}$) |
| **Qwen-Image + Gen-Searcher (Full Model)** | **31.52** | **SFT + Dual-Reward GRPO reinforcement learning** |

### Key Findings
- **Complementary Dual Rewards**: Removing either $R_{\text{text}}$ or $R_{\text{image}}$ causes substantial performance drops (1.93 and 2.16 points, respectively). Pure image rewards suffer from high generator variance, whereas pure text rewards encourage overly verbose prompts that are poorly calibrated for visual diffusion.
- **Cross-Model Transferability**: Despite being trained solely with Qwen-Image-Edit rollouts during RL, Gen-Searcher generalizes effectively across diverse downstream generators, improving Seedream 4.5 by 16.28 points and boosting top-tier proprietary Nano Banana Pro by 2.92 points to a benchmark-leading 53.30.
- **Visual Correctness as the Primary Lever**: Across open-source generators, visual correctness improves markedly (e.g., from 7.20 to 26.09 on Qwen-Image). For Nano Banana Pro, virtually all performance gains stem from visual correctness (34.99 to 44.04), proving that visual image search provides critical appearance grounding absent in text-only search systems.

## Highlights & Insights
- **Pioneering Agentic RL for Visual Generation**: Bridges multi-hop agentic search with image synthesis, demonstrating that reinforcement learning can instill deliberate web browsing and visual evidence retrieval habits into generative agents.
- **Dual-Reward Formulation Tames Downstream Noise**: Mitigates stochastic sampling variance in downstream diffusion models by coupling end-task generation rewards with dense textual sufficiency feedback.
- **Decoupled Plug-and-Play Inference**: The search agent acts as a standalone, model-agnostic inference frontend that can augment arbitrary proprietary or open-source image generation systems without modifying generator weights.

## Limitations & Future Work
- **Generator-Bound Failure Cases**: In instances where the agent retrieves fully accurate visual references and facts, downstream open-source generators may still fail due to native spatial composition or text-rendering weaknesses.
- **Latency and Inference Compute**: Multi-turn tool execution and webpage reading add noticeable computational latency, restricting usage in hard real-time interactive settings.
- **Open-Web Search Noise and Safety**: Querying real-world web engines exposes the model to low-resolution images, copyrighted assets, and unverified data, demanding more sophisticated perceptual filtering and safety guardrails.

## Related Work & Insights
- **vs RAG-based T2I (Re-Imagen / RetFusion / M2IO-R1)**: Traditional RAG relies on static vector stores and single-step similarity lookup; Gen-Searcher dynamically navigates open-web environments through multi-step search, browsing, and multi-modal evidence synthesis.
- **vs Training-Free Search Workflows (IA-T2I / Mind-Brush)**: Heuristic prompting pipelines lack adaptive recovery from uninformative search results; Gen-Searcher learns policy-level query refinement and evidence aggregation via RL.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic multimodal deep search agent trained via agentic RL for image generation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Introduces KnowGen, releases two large-scale datasets, and evaluates across multiple open-source and proprietary backbones.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive ablation studies, and clear presentation of motivation and trade-offs.
- Value: ⭐⭐⭐⭐⭐ Open-sources all data, models, and code, establishing a critical foundation for search-augmented visual synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Generation Navigator: A State-Aware Agentic Framework for Image Generation](https://en.papernotes.org/NeurIPS2026/image_generation/generation_navigator_a_state-aware_agentic_framework_for_image_generation/)
- [\[NeurIPS 2026\] MaskSense: Confronting the Visual Exploration Trap in Masked Image Generation](https://en.papernotes.org/NeurIPS2026/image_generation/masksense_confronting_the_visual_exploration_trap_in_masked_image_generation/)
- [\[ECCV 2026\] GenAgent: Scaling Text-to-Image Generation via Agentic Multimodal Reasoning](https://en.papernotes.org/ECCV2026/image_generation/genagent_scaling_text-to-image_generation_via_agentic_multimodal_reasoning/)
- [\[CVPR 2026\] Agentic Retoucher for Text-To-Image Generation](../../CVPR2026/image_generation/agentic_retoucher_for_texttoimage_generation.md)
- [\[CVPR 2026\] RebRL: Reinforcing Discrete Visual Diffusion Models with Rebalanced Timestep Credits](../../CVPR2026/image_generation/rebrl_reinforcing_discrete_visual_diffusion_models_with_rebalanced_timestep_cred.md)

</div>

<!-- RELATED:END -->
