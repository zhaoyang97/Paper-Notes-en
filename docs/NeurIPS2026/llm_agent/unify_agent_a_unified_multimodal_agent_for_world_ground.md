---
title: >-
  [Paper Note] Unify-Agent: A Unified Multimodal Agent for World-Grounded Image Synthesis
description: >-
  [NeurIPS 2026][llm_agent][Unified Multimodal Model] The first end-to-end unified multimodal agent for world-grounded image synthesis, addressing long-tail factual hallucinations via cognitive gap detection, multimodal evidence retrieval, and grounded recaptioning.
tags:
  - NeurIPS 2026
  - llm_agent
  - Unified Multimodal Model
  - World Grounding
  - Image Synthesis
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/unify_agent_a_unified_multimodal_agent_for_world_ground/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/unify_agent_a_unified_multimodal_agent_for_world_ground/) for clean math rendering, diagrams, and cross-venue search.

# Unify-Agent: A Unified Multimodal Agent for World-Grounded Image Synthesis

**Conference**: NeurIPS 2026  
**arXiv**: [2603.29620](https://arxiv.org/abs/2603.29620)  
**Area**: LLM Agent  
**Keywords**: Multimodal Agent; Unified Multimodal Model; World Knowledge Grounding; Factual Image Synthesis; Grounded Recaptioning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/unify_agent_a_unified_multimodal_agent_for_world_ground/](https://en.papernotes.org/NeurIPS2026/llm_agent/unify_agent_a_unified_multimodal_agent_for_world_ground/)  

## TL;DR
Addressing the failure of existing unified multimodal models on long-tail concepts due to frozen parametric memory, Unify-Agent reformulates image generation into an end-to-end interleaved decision pipeline (Think, Research, Recaption, Generate), leveraging the synergy between VAE perceptual latents and ViT semantic representations to achieve high-fidelity, world-grounded image synthesis.

## Background & Motivation
Recent advances in text-to-image (T2I) generation have substantially improved visual realism, controllability, and aesthetic diversity. However, when prompts involve real-world entities—such as public figures, cultural symbols, rare intellectual properties (IPs), historical scenes, or scientific phenomena—models often fail drastically. In these scenarios, generation failures do not stem from deficient rendering quality or blurry textures, but rather from the model's fundamental lack of prior knowledge regarding the target entity's identity-defining appearance cues and visual traits. While unified multimodal models (UMMs) naturally integrate visual comprehension and image generation within a shared backbone, they remain strictly closed-book systems. Because world knowledge is permanently frozen in model parameters during pretraining, it cannot be dynamically updated at inference time, leading to severe identity drift and visual hallucinations on long-tail concepts.

Transitioning from closed-book generation to open-book agentic retrieval offers a promising pathway to overcome this bottleneck, yet existing agentic generation systems rely on brittle multi-stage pipelines. They typically stitch together a frozen text-only LLM planner, external web search APIs, and a standalone image generator. This loose coupling rigidly separates multimodal reasoning from visual synthesis and causes cascading errors. More crucially, directly injecting raw retrieved multimodal evidence into the generator introduces severe modality conflict: retrieved text often introduces redundant semantics lacking fine-grained visual details, while retrieved reference images frequently carry irrelevant backgrounds or clash with user-specified compositions. What is fundamentally missing is the capability to distill heterogeneous external knowledge into a structured, synthesis-ready visual specification that simultaneously preserves identity fidelity and adheres to user intent.

This paper tackles the challenge by unifying reasoning, active retrieval, and continuous latent generation within a single end-to-end multimodal architecture. The key insight is that generative priors can directly reinforce multimodal understanding: low-level continuous latents from the generative VAE (capturing texture, material, and local geometry) and high-level semantic tokens from the ViT encoder mutually complement each other, empowering the model to interpret retrieved visual references and translate them into precise textual specifications. **Core idea: reframe world-grounded image synthesis as an end-to-end unified decision trajectory comprising cognitive gap detection (Think), sequential multimodal evidence acquisition (Research), evidence-grounded recaptioning (Recaption), and visual synthesis (Generate), explicitly disentangling identity-preserving constraints from scene-compositional requirements.**

## Method

### Overall Architecture
Unify-Agent is built upon Bagel, a unified multimodal foundation model adopting a Mixture-of-Transformers (MoT) architecture that integrates discrete autoregressive language modeling with continuous latent flow matching. Through sequence packing and a dual-loss objective, Unify-Agent executes a cohesive four-stage probabilistic generative trajectory: evaluating internal parametric memory to detect missing visual attributes (Think); sequentially acquiring textual context followed by visual reference images (Research); transforming multimodal evidence into a structured specification with disentangled constraints (Recaption); and finally synthesizing the target image via flow matching conditioned on refined visual anchors and recaptions (Generate).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input prompt $x$"] --> B["Cognitive gap detection<br/>Evaluate parametric memory to decide if external search is needed"]
    B --> C["Sequential multimodal evidence acquisition<br/>Textual disambiguation followed by context-aware visual retrieval"]
    C --> D["Evidence-grounded recaptioning<br/>Synergy of VAE latents & ViT tokens disentangling identity and scene"]
    D --> E["Evidence-grounded visual synthesis<br/>Rectified flow matching conditioned on recaption and visual anchors"]
```

### Key Designs

**1. Cognitive gap detection: proactive search decision based on internal memory reflection**

Standard generative models passively attempt to synthesize any prompt, inevitably resulting in hallucinations when encountering unseen entities. Unify-Agent introduces an explicit reflection stage at the start of inference. The model decomposes the prompt $x$ into semantic dimensions such as target identity, scene layout, style, and photographic attributes, and then evaluates whether visually critical features (e.g., facial geometry, signature hairstyles, unique attire, or specific object textures) are absent from its parametric memory. This cognitive gap is formulated as a latent state variable:

$$g \sim p_\theta(g \mid x)$$

When the model identifies a non-empty set of missing visual attributes $\mathcal{M}(x) = \{m_1, \dots, m_K\} \neq \emptyset$, it activates external tool use and enters the research stage; otherwise, it proceeds directly to image synthesis. This mechanism prevents redundant retrieval overhead for common concepts while ensuring factual grounding for obscure concepts.

**2. Sequential multimodal evidence acquisition: text-guided contextual visual search**

Searching for visual references using only raw entity names frequently leads to ambiguity and noisy web images. Unify-Agent proposes a sequential "text-first, image-second" retrieval policy $p_\theta(\tau_t, \tau_v \mid x, g)$. The agent first issues an external text query $q_t$ to retrieve textual evidence $E_t$ containing entity disambiguation, categorical background, and role-specific descriptions, establishing a high-level semantic scaffold.

Conditioned on the original instruction, the gap state, and the retrieved text, the agent formulates a context-aware visual query $q_v \sim p_\theta(q_v \mid x, g, \tau_t)$ to fetch candidate reference images $\widetilde{E}_v = \{v_1, \dots, v_n\}$. A lightweight multimodal evaluator then scores candidates across four criteria (identity consistency, subject salience, image clarity, and watermark cleanliness) and selects the Top-2 images as visual anchors $E_v$:

$$E_v = \operatorname*{arg\,top2}_{v_i \in \widetilde{E}_v} \sum_{k=1}^4 \lambda_k s_k(v_i \mid x, E_t)$$

These high-quality reference images provide concrete perceptual appearance anchors, compensating for the lack of fine-grained spatial details in pure text retrieval.

**3. Evidence-grounded recaptioning: unified executable specification disentangling identity and composition**

Feeding raw web texts and reference images directly into an image generator causes significant instruction interference: unstructured text brings irrelevant noise, while raw images often impose conflicting poses or background elements. Unify-Agent adopts a grounded recaptioning module as an abstraction and filtering layer, consolidating multimodal evidence into a synthesis-oriented textual specification $c = \mathcal{C}(x, E_t, E_v)$.

The recaption strictly disentangles two orthogonal constraint sets: **identity-preserving constraints** (capturing subject-specific facial traits, signature symbols, and canonical color palettes) and **scene-compositional constraints** (encoding user-specified posture, garment variations, environmental atmosphere, and lighting styles). During recaption generation, the model leverages both high-level semantic tokens from the ViT encoder (capturing categorical identity and global context) and low-level perceptual continuous latents from the frozen VAE (preserving fine-grained textures, materials, and local geometry). This dual representation enables the model to accurately interpret visual evidence and formalize it into an executable specification for the generator.

**4. Evidence-grounded visual synthesis: noise-free conditioned image generation**

Once the recaption $c$ and visual anchors $\tau_v$ are constructed, the final image generation is strictly conditioned on the distilled signals:

$$y \sim p_\theta(y \mid c, \tau_v)$$

By enforcing formal conditional independence from the lengthy and noisy upstream reasoning history $(x, g, \tau_t)$, the generation expert is shielded from intermediate text-reasoning artifacts. The flow-matching generator focuses entirely on mapping the refined textual specification and visual anchors into continuous latent space, ensuring both strict identity fidelity to the real-world entity and full alignment with user compositional requirements.

### Loss & Training
To master both discrete agentic trajectories and continuous latent generation within a single backbone, Unify-Agent is fine-tuned on 143K high-quality multimodal trajectories curated via rejection sampling. The joint objective combines understanding and generation losses:

$$\mathcal{L}_{\text{SFT}} = \mathcal{L}_{\text{text}} + \mathcal{L}_{\text{image}}$$

- **Text Understanding & Reasoning Loss $\mathcal{L}_{\text{text}}$**: Autoregressive next-token cross-entropy loss over reasoning, tool invocation, and recaption tokens, with upweighted loss on special structural boundary tokens such as `<think>`, `<tool_call>`, and `<recaption>`;
- **Image Generation Loss $\mathcal{L}_{\text{image}}$**: Latent flow-matching velocity field regression objective within the continuous VAE latent space:

$$\mathcal{L}_{\text{image}} = \mathbb{E}_{t \sim \mathcal{U}(0, 1), z_t} \left\| u_\theta(z_t, t; C) - u^\star(z_t, t) \right\|_2^2$$

A hybrid attention masking strategy regulates cross-modal information flow, preserving the causal structure of text deliberation while preventing historical search text from interfering with continuous image latent generation.

## Key Experimental Results

### Main Results
The authors evaluate Unify-Agent on the proposed FactIP benchmark (2,462 prompts across 12 categories of long-tail IPs, evaluated against ground-truth seed images across Clarity, Content, Aesthetics, and Relevance).

| Category / Model | Architecture | Clarity | Content | Aesthetics | Relevance | Overall |
|---|---|---|---|---|---|---|
| **FLUX.1-dev** | Generation Only (Diffusion) | 92.5 / 89.0 / 91.8 | 51.9 / 40.4 / 37.7 | 78.4 / 75.8 / 80.3 | 17.0 / 8.2 / 18.2 | 28.9 |
| **SD-3.5-large** | Generation Only (Diffusion) | 85.4 / 82.5 / 81.1 | 44.3 / 23.2 / 32.1 | 75.3 / 68.1 / 74.5 | 18.0 / 5.9 / 20.2 | 27.5 |
| **Bagel (Base)** | Unified MLLM (MoT) | 91.4 / 91.8 / 90.6 | 68.5 / 59.1 / 65.0 | 81.6 / 83.3 / 87.2 | 39.9 / 44.0 / 50.7 | 50.9 |
| **Bagel-CoT** | Unified MLLM + CoT | 90.7 / 90.8 / 90.5 | 66.4 / 53.7 / 62.3 | 80.3 / 79.3 / 85.0 | 36.2 / 34.7 / 47.4 | 47.0 |
| **Emu3.5** | Unified MLLM | 94.8 / 92.7 / 94.3 | 64.0 / 54.5 / 69.3 | 85.2 / 84.5 / 90.6 | 49.7 / 44.4 / 60.8 | 57.2 |
| **Unify-Agent (Ours)** | Unified Multimodal Agent | 92.4 / 91.5 / 90.7 | 75.8 / 76.1 / 73.6 | 83.3 / 86.0 / 86.4 | **67.3 / 71.8 / 78.2** | **73.2** |
| *GPT-Image-1.5* | Commercial Closed Model | 94.4 / 94.2 / 95.6 | 82.7 / 73.2 / 77.9 | 89.5 / 88.1 / 93.8 | 62.6 / 61.5 / 77.2 | 69.9 |
| *Seedream-5* | Commercial Closed Model | 95.0 / 86.0 / 88.1 | 86.7 / 94.3 / 83.5 | 90.3 / 87.1 / 91.7 | 84.3 / 91.8 / 87.1 | 87.3 |

*(Note: Sub-columns correspond to Character / Object / Scene categories, respectively)*

On the WiSE world-knowledge benchmark, Unify-Agent achieves an Overall score of 0.77, setting the state-of-the-art among unified open-source models (surpassing Bagel's 0.52 and Bagel-CoT's 0.70). On KiTTEN, it attains 4.08 (outperforming Imagen-3's 3.50), while also dominating T2I-FactBench across single and multi-concept composition settings.

### Ablation Study
The ablation study on FactIP demonstrates the individual contributions of pipeline stages, constraint types, and architectural modules:

| Variant | Clarity | Content | Aesthetics | Relevance | Overall |
|---|---|---|---|---|---|
| **Vanilla Bagel (Baseline)** | 91.3 | 64.2 | 84.0 | 44.9 | 50.9 |
| **w/o Text-Search** | 90.7 (-0.6) | 70.9 (+6.7) | 84.3 (+0.3) | 64.6 (+19.7) | 65.4 (+14.5) |
| **w/o Image-Search** | 92.1 (+0.8) | 73.1 (+8.9) | 85.0 (+1.0) | 50.8 (+5.9) | 56.2 (+5.3) |
| **w/o Recaption** | 83.0 (-8.3) | 69.0 (+4.8) | 74.5 (-9.5) | 60.2 (+15.3) | 62.9 (+12.0) |
| **Recaption w/o Identity-preserving** | 91.5 (+0.2) | 72.6 (+8.4) | 83.4 (-0.6) | 65.9 (+21.0) | 67.7 (+16.8) |
| **Recaption w/o Scene-compositional** | 90.7 (-0.6) | 70.8 (+6.6) | 80.7 (-3.3) | 68.6 (+23.7) | 68.2 (+17.3) |
| **Recaption Architecture w/o VAE** | 90.9 (-0.4) | 74.3 (+10.1) | 84.5 (+0.5) | 70.8 (+25.9) | 71.2 (+20.3) |
| **Recaption Architecture w/o ViT** | 88.6 (-2.7) | 68.4 (+4.2) | 81.1 (-2.9) | 58.7 (+13.8) | 61.4 (+10.5) |
| **Unify-Agent (Full)** | **91.2** | **75.2** | **85.2** | **72.4** | **73.2** |

### Key Findings
- **Image search is indispensable for factual identity consistency**: Removing image search drops Relevance from 72.4 to 50.8, proving that fine-grained visual identity cues cannot be recovered through textual retrieval alone.
- **Recaptioning resolves cross-modal evidence conflict**: Removing the recaptioning stage (passing raw evidence directly) drops the Overall score by 10.3 points and severely harms Clarity (-8.3) and Aesthetics (-9.5), confirming that raw multimodal inputs disrupt flow-matching latent dynamics.
- **Generative priors actively empower multimodal comprehension**: Eliminating VAE features from the recaption stage drops the score by 2.0 points, while removing ViT features causes an 11.8-point drop. This proves that low-level perceptual latents from the generative VAE and high-level semantic tokens from the ViT form a mutually reinforcing synergy.

## Highlights & Insights
- **End-to-End Unified Agent vs. Fragile API Stitching**: Unifies cognitive deliberation, external search, structured recaptioning, and continuous latent flow synthesis into a single model, eliminating API transmission latency and compounding cascading errors.
- **Dual VAE + ViT Perception in Recaptioning**: Unveils the mechanism where generative priors enhance understanding, showing that low-level continuous latent spaces provide texture and material details that semantic vision encoders typically miss.
- **Open-Book World Grounding Paradigm**: Generalizes the retrieval-augmented generation (RAG) concept to visual generation via an explicit Think-Research-Recaption-Generate trajectory, providing a scalable blueprint for open-world visual generation.

## Limitations & Future Work
- **One-Pass Sequential Execution**: The current pipeline follows a linear feedforward execution path, lacking interactive multi-turn exploration, reflection, and dynamic backtracking.
- **Context Capacity of Open-Source Backbones**: Current open-source base models (e.g., Bagel) are constrained in long-context attention, limiting the number of reference images that can be jointly analyzed.
- **Future Directions**: Scaling the architecture with reinforcement learning to explore iterative reflection and multi-step search loops for complex long-horizon visual creation.

## Related Work & Insights
- **vs T2I-Copilot / Mind-Brush**: These systems rely on external text LLMs calling search tools and standalone generation APIs without shared representations. Unify-Agent realizes native multimodal reasoning and generation within an end-to-end framework.
- **vs Native Unified Models (Janus-Pro / Emu3.5 / Bagel)**: Conventional unified models rely exclusively on parametric memory, struggling with rare concepts. Unify-Agent shifts from closed-book generation to open-book grounded agentic synthesis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering end-to-end unified multimodal agent framework with structured constraint disentanglement.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive validation across FactIP, WiSE, KiTTEN, and T2I-FactBench with comprehensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, coherent narrative, and rigorous probabilistic foundation.
- Value: ⭐⭐⭐⭐⭐ Bridges the gap between agent tool-use and continuous latent image synthesis, highly inspiring for future open-world multimodal systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillGen: Verified Inference-Time Agent Skill Synthesis](skillgen_verified_inference-time_agent_skill_synthesis.md)
- [\[ACL 2026\] ChartAgent: A Multimodal Agent for Visually Grounded Reasoning in Complex Chart Question Answering](../../ACL2026/llm_agent/chartagent_a_multimodal_agent_for_visually_grounded_reasoning_in_complex_chart_q.md)
- [\[ECCV 2026\] TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration](https://en.papernotes.org/ECCV2026/llm_agent/tir-agent_training_an_explorative_and_efficient_agent_for_image_restoration/)
- [\[NeurIPS 2026\] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization](opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt.md)
- [\[ECCV 2026\] From Gaze to Meaning: An AI Agent for Unified Zero-Shot Grounding and Explanation](https://en.papernotes.org/ECCV2026/llm_agent/from_gaze_to_meaning_an_ai_agent_for_unified_zero-shot_grounding_and_explanation/)

</div>

<!-- RELATED:END -->
