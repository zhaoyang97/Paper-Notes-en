---
title: >-
  [Paper Note] What if Agents Could Imagine? Reinforcing Open-Vocabulary HOI Comprehension through Generation
description: >-
  [NeurIPS 2026][LLM Pretraining][Open-Vocabulary Human-Object Interaction] ImagineAgent introduces an agentic framework that conducts supervised fine-tuning using the newly constructed hicodet-6K chain-of-thought dataset, equips the agent with a multimodal tool library (retrieval, cropping, and generative viewpoint transformation/outpainting), and applies GRPO reinforcement learning with a composite Hungarian F1 reward to significantly boost open-vocabulary HOI comprehension.
tags:
  - "NeurIPS 2026"
  - "LLM Pretraining"
  - "Open-Vocabulary Human-Object Interaction"
  - "Multimodal Large Language Models"
  - "Agentic Reinforcement Learning"
  - "Cognitive Mapping"
  - "Generative World Modeling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/what_if_agents_could_imagine_reinforcing_open-vocabulary_hoi_comprehension_throu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/what_if_agents_could_imagine_reinforcing_open-vocabulary_hoi_comprehension_throu/) for clean math rendering, diagrams, and cross-venue search.

# What if Agents Could Imagine? Reinforcing Open-Vocabulary HOI Comprehension through Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.11499](https://arxiv.org/abs/2602.11499)  
**OpenReview**: [https://openreview.net/forum?id=GHb5Ym3aMu](https://openreview.net/forum?id=GHb5Ym3aMu)  
**Paper**: [https://arxiv.org/abs/2602.11499](https://arxiv.org/abs/2602.11499)  
**Area**: Human Understanding  
**Keywords**: Open-Vocabulary Human-Object Interaction, Multimodal Large Language Models, Agentic Reinforcement Learning, Cognitive Mapping, Generative World Modeling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/what_if_agents_could_imagine_reinforcing_open-vocabulary_hoi_comprehension_throu/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/what_if_agents_could_imagine_reinforcing_open-vocabulary_hoi_comprehension_throu/)  

## TL;DR
ImagineAgent introduces an agentic framework that conducts supervised fine-tuning using the newly constructed hicodet-6K chain-of-thought dataset, equips the agent with a multimodal tool library (retrieval, cropping, and generative viewpoint transformation/outpainting), and applies GRPO reinforcement learning with a composite Hungarian F1 reward to significantly boost open-vocabulary HOI comprehension.

## Background & Motivation
Open-Vocabulary Human-Object Interaction (OV-HOI) detection aims to localize interacting human and object pairs within an image and identify their interaction verb as a `<human, object, action>` triplet. This fine-grained comprehension of human activities forms an essential building block for embodied robot manipulation, assistive technologies, and video surveillance. While Multimodal Large Language Models (MLLMs, such as the Qwen-VL family) exhibit impressive general cross-modal commonsense, applying them directly to fine-grained, long-tail, open-vocabulary HOI tasks presents severe hurdles. Existing zero-shot and open-vocabulary detectors predominantly rely on static detection backbones pre-trained on closed-set datasets like COCO, which introduces inductive bias and lacks flexible reasoning and verification capabilities for unseen interactions.

A close inspection reveals three fundamental perceptual and cognitive bottlenecks in native MLLMs for OV-HOI: first, the **perceptual-cognitive gap**, where models reliably detect individual person and object instances yet fail to establish coherent physical and semantic links between them; second, **cross-modal hallucination**, where strong textual priors overpower visual grounding to fabricate plausible-sounding but visually unsupported interactions; and third, **occlusion-induced ambiguity**, where suboptimal viewpoints and partial physical occlusions eliminate critical visual evidence (e.g., hand grasping or foot contact), misleading models into incorrect predictions.

Simply scaling model parameters fails to resolve these spatial occlusion and entity mismatch issues. The authors argue that overcoming these challenges requires endowing MLLMs with structured cognitive mapping, dynamic tool utilization, and imaginative viewpoint reconstruction. **Core idea: deconstruct OV-HOI into a two-stage cognitive pipeline, initialize policy via SFT on hicodet-6K reasoning chains, introduce a multimodal tool library featuring retrieval, high-resolution cropping, and diffusion-based viewpoint transformation, and refine the policy via group relative policy optimization (GRPO) with a composite reward balancing triplet F1 accuracy and tool efficiency.**

## Method

### Overall Architecture
ImagineAgent partitions OV-HOI into two tightly coupled stages: "Perception & Tool Selection" and "Cognition & Tool Augmentation". In the first stage, the agent detects all candidate human and object instances from the input image and forms an initial hypothesis space of interaction pairs. For candidate pairs exhibiting severe occlusion or visual ambiguity, the policy network dynamically selects appropriate tools from a multi-tool library (such as querying action definitions, cropping high-resolution local patches, or invoking generative models for outpainting and viewpoint transformation). In the second stage, external textual knowledge or augmented visual features are integrated into the context to perform structured cognitive reasoning, outputting final validated interaction triplets.

The complete inference and policy optimization pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image & Query"] --> B["Stage 1: Perception & Tool Selection<br/>Detect candidates and dynamically invoke tools"]
    B --> C["Stage 2: Cognition & Tool Augmentation<br/>Inject multimodal evidence and predict triplets"]
    C --> D["Triplet Predictions"]
    D --> E["Composite Reward Feedback<br/>Hungarian F1 score + tool efficiency"]
    E -->|GRPO trajectory updates| B
```

### Key Designs

**1. hicodet-6K Structured Chain-of-Thought Dataset Construction: Bridging the Perceptual-Cognitive Gap**

To resolve the lack of explicit intermediate cognitive steps in standard MLLM pipelines, the authors design a two-turn interactive synthesis pipeline. Using Qwen3-VL-32B on the HICO-DET training set, 16 independent policy rollouts per image are performed to enforce: (1) detecting human/object entities and deciding tool calls; (2) exhaustively pairing candidate entities; (3) scoring and verifying verb plausibility using visual evidence and action constraint dictionaries; and (4) compiling verified interaction triplets. Subsequently, Qwen-VL-Max serves as an expert validator to filter out trajectories containing factual errors, logical inconsistencies, or hallucinations, yielding 6,000 high-fidelity CoT samples for supervised fine-tuning (SFT) cold start, with an additional 8,000 valid trajectories serving as exploration data for the RL stage.

**2. Multimodal Tool Library: Mitigating Cross-Modal Hallucinations and Occlusion-Induced Ambiguity**

To equip the agent with proactive ambiguity-resolving abilities, the framework integrates a specialized multimodal toolset $\mathcal{T}$:
- **Fine-Grained Image Crop ($\mathcal{T}_c$)**: Extracts high-resolution crops around small objects or subtle hand-object interaction regions, enabling the model to inspect micro-level visual details.
- **Online RAG Semantic Retrieval ($\mathcal{T}_s, \mathcal{T}_a$)**: Uses the Qwen API to dynamically retrieve scene descriptions and exact action semantic definitions, anchoring open-vocabulary action terms to external knowledge and mitigating text-prior hallucinations.
- **Generative World Modeling via Outpaint and Viewpoint Transform ($\mathcal{T}_o, \mathcal{T}_v$)**: Integrates the unified multimodal diffusion model BAGEL. When critical entities are partially occluded or observed from suboptimal angles, the agent autonomously calls BAGEL to outpaint surrounding contexts or synthesize alternative viewpoints $I_{\text{aug}}$, allowing it to reason over an imagined reality.

**3. Composite Reward-Driven GRPO Reinforcement Learning: Harmonizing Accuracy and Tool Efficiency**

To avoid the collapse of tool invocation frequency observed during direct RL training, the agent is first cold-started with SFT on hicodet-6K and then trained with Group Relative Policy Optimization (GRPO). For each query, $G$ candidate rollout trajectories are sampled, and each trajectory $\tau$ receives a composite reward $R(\tau)$:
$$R(\tau) = R_{\text{hoi}} + R_{\text{format}}(\tau) + \mathbb{I}_{R_{\text{hoi}}(\tau)>0} \cdot R_{\text{tool}}(\tau)$$
Here, $R_{\text{format}}$ enforces adherence to structured reasoning formats, while $R_{\text{tool}}$ grants positive reward only when a tool execution directly yields a positive HOI prediction gain, preventing redundant tool calls. The primary accuracy reward $R_{\text{hoi}}$ solves a bipartite matching problem between predicted triplets and ground-truth annotations via the Hungarian algorithm, using the resulting F1-score as a continuous reward:
$$P = \frac{\text{TP}}{N_p}, \quad R = \frac{\text{TP}}{N_g}, \quad R_{\text{hoi}} = \frac{2 \cdot P \cdot R}{P + R + \epsilon}$$
A predicted triplet matches a ground-truth triplet if the spatial overlap for both human and object boxes satisfies $\text{IoU} > 0.5$ and the CLIP text cosine similarity for both verb and object labels exceeds $\delta = 0.8$.

### Loss & Training
During the SFT stage, negative log-likelihood loss is minimized over the synthesized reasoning chains:
$$\mathcal{L}_{\text{SFT}} = -\mathbb{E}_{\mathcal{W}\sim\mathcal{D}}\left[\sum_{t=1}^{T}\log p_{\theta}(z_{t}\mid\mathcal{X},\mathcal{Y},z_{<t})\right]$$
Training is conducted across 8 NVIDIA H20 GPUs using Adam with a learning rate of 1e-6 for 1 epoch (~2.5 hours). In the RL stage, policy $\pi_{\theta}$ is optimized using GRPO:
$$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\left(\min\left(\frac{\pi_{\theta}(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)}A_i, \text{clip}\left(\frac{\pi_{\theta}(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)}, 1-\epsilon, 1+\epsilon\right)A_i\right) - \beta \mathbb{D}_{\text{KL}}(\pi_{\theta}\|\pi_{\text{ref}})\right)\right]$$
Advantages $A_i$ are computed by normalizing rewards across the group of trajectories. The learning rate is set to 5e-7 with KL regularization coefficient $\beta=0.04$, training for 1,000 steps (~40 hours).

## Key Experimental Results

### Main Results
Evaluations are conducted on HICO-DET and the large-vocabulary SWIG-HOI benchmark under zero-shot / open-vocabulary settings. ImagineAgent, built upon Qwen3-VL-8B without pre-trained object detectors (detector-free), substantially outperforms existing methods.

| Dataset | Setting / Group | Method | Unseen mAP | Seen / Rare mAP | Full mAP |
|---|---|---|---|---|---|
| HICO-DET | Detector Pre-trained | CLIP4HOI (NeurIPS 2023) | 28.47 | 35.48 | 34.08 |
| HICO-DET | Detector Pre-trained | HOIGen (ACM MM 2024) | 31.01 | 34.57 | 33.86 |
| HICO-DET | Open-Vocabulary (Detector-Free) | CMD-SE (CVPR 2024) | 16.70 | 23.95 | 22.35 |
| HICO-DET | Open-Vocabulary (Detector-Free) | INP-CC (ICCV 2025) | 17.38 | 24.74 | 23.12 |
| HICO-DET | Open-Vocabulary (Base Model) | Qwen3-VL-8B (Base) | 19.41 | 18.24 | 18.47 |
| HICO-DET | Open-Vocabulary (Agentic) | **ImagineAgent (Ours)** | **37.85** | **36.49** | **36.76** |
| SWIG-HOI | Open-Vocabulary (Prior Best) | INP-CC (ICCV 2025) | 11.02 | 16.74 | 16.74 |
| SWIG-HOI | Open-Vocabulary (Base Model) | Qwen3-VL-8B (Base) | 11.61 | 7.05 | 7.25 |
| SWIG-HOI | Open-Vocabulary (Agentic) | **ImagineAgent (Ours)** | **14.70** | **21.16** | **20.84** |

### Ablation Study
Ablation experiments on HICO-DET validate the individual contributions of training stages, tool modules, and reward components:

| Config / Variant | Unseen mAP | Seen mAP | Full mAP | Note |
|---|---|---|---|---|
| **Full model (ImagineAgent)** | **37.85** | **36.49** | **36.76** | SFT (750 steps) + RL (1000 steps) |
| SFT only (hicodet-6K) | 28.24 | 26.98 | 27.23 | Lacks RL policy exploration (-9.53% mAP) |
| RL only (GRPO) | 25.33 | 24.34 | 24.54 | Without CoT initialization, tool calling degrades |
| Base Model (Qwen3-VL-8B) | 19.41 | 18.24 | 18.47 | Vanilla model with zero adaptation |
| w/o Image Crop | 37.69 | 35.19 | 35.69 | Loses fine-grained hand-object contact details |
| w/o Action Explanation | 37.37 | 34.17 | 34.81 | Drops performance most among tools (-1.95% mAP) |
| w/o Viewpoint Transform | 37.82 | 34.90 | 35.48 | Fails to resolve severe perspective occlusion |
| w/o Outpaint | 37.58 | 35.10 | 35.61 | Missing surrounding context expansion |
| w/o HOI Accuracy Reward ($R_{\text{hoi}}$) | 33.75 | 32.34 | 32.62 | Severe degradation without bipartite matching |
| w/o Hungarian Matching | 35.62 | 34.53 | 34.75 | Simplified matching fails to penalize false pairings |
| w/o Tool-Usage Reward ($R_{\text{tool}}$) | 36.62 | 35.42 | 35.66 | Policy lacks explicit incentive for tool efficiency |

### Key Findings
- **Synergistic Power of SFT and RL**: Supervised fine-tuning on hicodet-6K boosts Full mAP from 18.47% to 27.23% by instilling structured cognitive mapping, while GRPO exploration further elevates performance to 36.76% mAP, demonstrating that structured CoT cold start is essential before RL policy refinement.
- **Critical Tool Complementarity**: Removing action semantic explanation (-1.95% mAP) or viewpoint transformation (-1.28% mAP) causes the sharpest performance drops, confirming that external knowledge disambiguation and generative imagination directly resolve MLLM cross-modal hallucinations and physical occlusions.
- **Extreme Data Efficiency**: By synthesizing verifiable reasoning chains and incorporating pairwise matching rewards, ImagineAgent requires only ~36.7% of the training data used by conventional methods while outperforming prior open-vocabulary SOTA by over 13% mAP on Unseen interactions.
- **Superiority over Frontier Proprietary MLLMs**: On HICO-DET, proprietary frontier models GPT-5 (23.18% Full mAP) and Gemini 3.0 Pro (22.06% Full mAP) lag substantially behind ImagineAgent (36.76% mAP), demonstrating that general scaling alone cannot substitute for structured agentic cognitive mapping and active visual verification.

## Highlights & Insights
- **Cognitive Agent Paradigm**: Instead of relying on a monolithic feed-forward model to predict dense triplets directly, this work decouples perception from cognition, transforming the MLLM into an active agent that gathers evidence and "imagines" occluded viewpoints.
- **High-Fidelity Verifiable CoT Synthesis**: The hicodet-6K generation pipeline explicitly structures object localization, tool selection, exhaustive entity pairing, and commonsense pruning, providing a principled paradigm for synthetic reasoning data in visual-action domains.
- **World Models as Inference Tools**: By treating diffusion-based view synthesis (BAGEL) as an on-demand tool, the framework bridges the gap between generative world modeling and discriminative visual reasoning, effectively solving single-view occlusion ambiguities.

## Limitations & Future Work
- **Incomplete HOI Matching under Dense Crowds**: Error analysis shows that incomplete HOI matching accounts for 39.7% of errors, revealing that exhaustive pairing becomes prone to missed detections when complex scenes contain numerous overlapping entities.
- **Inference Latency of Diffusion Generation**: Invoking multimodal diffusion models during test-time adds computational overhead and latency, prompting future exploration into distilled single-step viewpoint synthesis networks.
- **Tool Library Generalization**: Tool invocations currently rely on a fixed heuristic library; expanding the toolkit to 3D point cloud reconstruction and physical contact physics simulators could further enhance robustness for robotic deployment.

## Related Work & Insights
- **vs. INP-CC / CMD-SE**: Prior open-vocabulary HOI frameworks rely primarily on static prompts and concept calibration, remaining incapable of recovering genuinely occluded visual features. ImagineAgent actively reconstructs alternate perspectives via generative tools to overcome occlusion ambiguity.
- **vs. Standard MLLMs (Qwen-VL / GPT-4o)**: General MLLMs frequently suffer from pairing hallucinations and lack structured verification. ImagineAgent combines cognitive mapping SFT with Hungarian matching RL, enabling an 8B model to achieve state-of-the-art fine-grained interaction reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of generative viewpoint transformation, agentic tool usage, and RL for open-vocabulary HOI]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across HICO-DET and SWIG-HOI with multi-level ablations on stages, tools, and reward designs]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear articulation of three core bottlenecks, well-structured methodology, and robust experimental presentation]
- Value: ⭐⭐⭐⭐⭐ [Sets a new benchmark in open-vocabulary human-object interaction understanding with high training data efficiency]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] Plan, Posture and Go: Towards Open-Vocabulary Text-to-Motion Generation](../../ECCV2024/llm_pretraining/plan_posture_and_go_towards_open-vocabulary_text-to-motion_generation.md)
- [\[ICML 2026\] If open source is to win, it must go public](../../ICML2026/llm_pretraining/if_open_source_is_to_win_it_must_go_public.md)
- [\[CVPR 2026\] Reconstructing CLIP for Open-Vocabulary Dense Perception](../../CVPR2026/llm_pretraining/reconstructing_clip_for_open-vocabulary_dense_perception.md)
- [\[ICML 2026\] Names Don't Matter: Symbol-Invariant Transformer for Open-Vocabulary Learning](../../ICML2026/llm_pretraining/names_dont_matter_symbol-invariant_transformer_for_open-vocabulary_learning.md)
- [\[NeurIPS 2026\] Learning What to Predict: Downstream-Guided Task Design for Continued Pretraining](https://en.papernotes.org/NeurIPS2026/llm_pretraining/learning_what_to_predict_downstream_guided_task_design_for_continued_pretra/)

</div>

<!-- RELATED:END -->
