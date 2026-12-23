---
title: >-
  [Paper Note] OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Agent] An open recipe for training frontier multimodal deep search agents via Wikipedia path multi-hop data curation, unified active perception tools, and multi-turn fatal-aware GRPO with one-sided advantage clamping.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multimodal Agent
  - Deep Search
  - Reinforcement Learning
date: 2026-10-31
content_hash: c7d9a1e4b8f03261
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents/) for clean math rendering, diagrams, and cross-venue search.

# OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05185](https://arxiv.org/abs/2605.05185)  
**OpenReview**: [https://openreview.net/forum?id=V30OG7luk1](https://openreview.net/forum?id=V30OG7luk1)  
**Area**: Multimodal VLM  
**Keywords**: multimodal agent, deep search, reinforcement learning, fatal-aware masking, visual tool use  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents/)  

## TL;DR
To overcome proprietary training barriers and cascading multi-turn failures in frontier multimodal search agents, OpenSearch-VL introduces an entirely open recipe encompassing Wikipedia graph-based multi-hop VQA synthesis, a unified active perception and retrieval tool suite, and a multi-turn fatal-aware GRPO algorithm featuring one-sided advantage clamping.

## Background & Motivation
Multimodal deep search represents a crucial evolutionary frontier for multimodal large language models (MLLMs), transforming passive perceptual systems into proactive agents capable of active visual investigation, multi-source fact verification, and multi-step reasoning. However, reproducing frontier-grade multimodal search agents remains extremely difficult for the broader research community. Top-tier systems are almost exclusively built and held privately by commercial corporations, whose data filtering criteria, expert trajectory synthesis pipelines, and reinforcement learning recipes are undisclosed. Compounding the data scarcity, conventional VQA pipelines frequently suffer from severe shortcut collapse: when questions are directly generated from images, agents quickly learn to exploit shallow visual cues or single-hop reverse image lookups, completely bypassing the intended multi-step reasoning and information seeking.

Beyond data generation, applying agentic reinforcement learning (Agentic RL) to long-horizon, multi-tool interactions introduces fundamental credit assignment challenges. As an agent engages in sequential reasoning and tool execution, real-world interactions inevitably encounter fatal errors—such as malformed tool calls, API timeouts, or infinite polling loops—that render the remainder of the rollout invalid. Existing RL paradigms either completely discard such aborted rollouts (which wastes constructive exploration that occurred before the failure point) or indiscriminately compute gradients across the entire sequence (which injects severe gradient noise from corrupted post-failure tokens). Furthermore, real-world visual inputs frequently exhibit resolution limits, motion blur, and perspective skew. Search-only agents lacking active visual preprocessing tools inevitably fail when their perceptual input is compromised.

To address these interconnected challenges, this work introduces OpenSearch-VL, delivering a fully transparent, open-source recipe across dataset construction, tool environment design, and policy optimization. **Core idea: decouple visual anchors from target entities via constrained Wikipedia graph walks and fuzzy rewriting to suppress single-hop shortcuts, unify active image restoration with open-web retrieval, and optimize long-horizon trajectories using fatal-aware GRPO that masks post-collapse tokens while preserving valid pre-failure reasoning via one-sided advantage clamping.**

## Method

### Overall Architecture
OpenSearch-VL establishes an end-to-end framework encompassing synthetic data generation, supervised fine-tuning (SFT) initialization, and long-horizon multimodal reinforcement learning. First, the pipeline extracts constrained multi-hop paths from the English Wikipedia hyperlink graph, applies fuzzy entity rewriting and source-anchored visual grounding to produce shortcut-free VQA instances, and injects controlled visual degradations to yield a 36k expert trajectory dataset and an 8k RL query set. Next, the agent interacts within a unified multimodal environment $\mathcal{E}$ equipped with active perceptual tools (Crop, OCR, Sharpen, SuperResolution, PerspectiveCorrect) and external knowledge retrieval tools (TextSearch, ImageSearch). Finally, the policy is trained using a multi-turn fatal-aware GRPO algorithm that handles cascading execution failures and balances terminal outcomes with intermediate search quality.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Wikipedia Entity Graph & Multimodal Corpora<br/>Raw hyperlinked knowledge graph and visual seed pairs"] --> B["Source-Anchor Multi-Hop Data Synthesis<br/>Path sampling·fuzzy rewriting·source grounding·degradation"]
    B --> C["SFT Cold-Start Model<br/>Supervised fine-tuning on multi-turn expert trajectories"]
    C --> D["Unified Active Perception & Retrieval Tool Suite<br/>Interleaved image restoration/crop/OCR and web search"]
    D --> E["Fatal-Aware GRPO with One-Sided Advantage Clamping<br/>Cascading error truncation·prefix gradient preservation·composite reward"]
    E --> F["Frontier Multimodal Deep Search Agent<br/>OpenSearch-VL final policy model"]
```

### Key Designs

**1. Source-Anchor Multi-Hop Data Synthesis: Eliminating Retrieval Shortcuts via Entity Decoupling**
Directly prompting an MLLM over images tends to produce perception-level queries solvable in a single pass. To mandate genuine multi-hop exploration, the curation pipeline models Wikipedia as a directed graph $\mathcal{G}=(\mathcal{V},\mathcal{E})$ and samples constrained random walks of length $h \in \{2,3,4\}$: $P = (v_0 \xrightarrow{\rho_1} v_1 \xrightarrow{\rho_2} \dots \xrightarrow{\rho_h} v_h)$, filtering out hub nodes with in-degree $>10{,}000$ to prevent semantic ambiguity. Crucially, each node is assigned an explicit role: $v_0$ is the visual source anchor (grounded to a Wikimedia image via CLIP similarity), $v_1, \dots, v_{h-1}$ are intermediate bridge entities, and $v_h$ supplies the target attribute answer $a$. Intermediate entities are fuzzified from $v_{h-1}$ backward to $v_0$ via relational descriptors under three strict invariants:
$$a(q_f) = a(q_t), \quad |\mathcal{R}(q_f)| = 1, \quad \left( \bigcup_{j=0}^h \mathrm{aliases}(v_j) \right) \cap q_f = \emptyset$$
enforcing answer preservation, unique entity resolution under world knowledge, and zero leakage of entity surface names or aliases. The anchor $v_0$ is then replaced with a visual referring expression (e.g., "the building in the image"), compelling the model to first ground the image and then traverse intermediate relational steps before reaching $a$. Finally, 10% of samples receive synthetic blur, downsampling, and perspective distortion to cultivate proactive visual restoration behaviors.

**2. Unified Active Perception and Retrieval Tool Suite: Coupling Visual Repair with Web Evidence**
Real-world visual search queries frequently fail not because of flawed retrieval logic, but because the input image is blurry, low-resolution, or skewed. OpenSearch-VL equips the agent with a unified tool suite $\mathcal{T} = \mathcal{T}_v \cup \mathcal{T}_s$ spanning three distinct capabilities: external retrieval (TextSearch integrating Serper, Jina Reader, and Qwen3-32B summarization; ImageSearch powered by reverse visual entity lookup), active image enhancement (Sharpen via unsharp-masking $I_{\text{out}} = (1+\alpha)I - \alpha G_\sigma * I$; SuperResolution using EDSR $\times 4$ upscaling; PerspectiveCorrect utilizing Canny edge detection and four-point homography warping), and attention & parsing (Crop for isolating dense sub-regions; OCR via layout-aware PaddleX document parsing). Visual tool outputs are appended monotonically to the active visual context $\mathcal{I}_l = \{I_0\} \cup \{o_k: k < l, o_k \in \mathcal{O}^{\text{img}}\}$ and bypass token-level generation losses, enabling the agent to cross-reference multi-hop visual transformations against the original canvas.

**3. Fatal-Aware Reinforcement Learning with One-Sided Advantage Clamping: Rescuing Valid Prefixes from Cascading Failures**
In unconstrained multi-turn environments, stochastic tool errors frequently induce irrecoverable cascades. Existing RL strategies either discard the entire trajectory (sacrificing valid pre-failure reasoning) or train over the entire sequence (injecting noisy gradients from collapsed steps). OpenSearch-VL tracks consecutive tool-execution errors via a stateful counter $n_{\text{err}}^{(l)}$, identifying the fatal step $f_i = \min\{l: n_{\text{err}}^{(l)}=K\}$ at $K=3$ consecutive failures. A fatal-aware token mask $M(y_{i,t}) = M_{\text{gen}}(y_{i,t}) \cdot \mathbb{1}[s(t) < f_i]$ completely zeroes out loss contributions from tokens generated after the fatal step. Furthermore, because fatal trajectories lack a terminal answer reward, standard group-normalized scores $\widetilde{r}_i = (r(\tau_i) - \mu_{\mathcal{G}})/(\sigma_{\mathcal{G}} + \delta)$ are typically negative, which would pathologically penalize constructive reasoning prior to failure. To prevent this, the method introduces one-sided advantage clamping:
$$\hat{A}_i = \begin{cases} \widetilde{r}_i, & \text{if } f_i = L_i + 1 \text{ (non-fatal trajectory)}, \\ \max(\widetilde{r}_i, 0), & \text{if } f_i \le L_i \text{ (fatal trajectory)}. \end{cases}$$
This ensures that if a fatal trajectory's pre-failure reasoning outperforms the local group baseline, its viable prefix receives constructive reinforcement; conversely, if its partial score falls below the group baseline, the advantage clamps to 0, providing zero gradient rather than an unmerited penalty.

### Loss & Training
Training proceeds in two sequential phases. In the SFT phase, the base MLLM undergoes full-parameter fine-tuning on 36,592 expert trajectories generated by Claude Opus 4.6 and dual-filtered by GPT-4o outcome judges and GPT-5.4 process judges, with environmental observations masked from autoregressive loss computation ($M_{\text{gen}}$).

In the RL phase, the agent is trained via multi-turn fatal-aware GRPO over a composite reward balancing format fidelity, terminal correctness, and intermediate search query quality:
$$r(\tau) = r_{\text{fmt}}(\tau) \cdot \left[ \alpha r_{\text{acc}}(\tau) + (1-\alpha) r_{\text{query}}(\tau) \right]$$
where $\alpha=0.8$; $r_{\text{fmt}} \in [0,1]$ enforces contiguous `<think>` and `<tool_call>`/`<response>` formatting as a multiplicative gate; $r_{\text{acc}} \in \{0,1\}$ checks final answer equivalence (aborted fatal trajectories are deterministically assigned 0); and $r_{\text{query}} \in [0,1]$ provides dense feedback scored over valid pre-fatal prefixes along relevance, progression, signal-to-noise ratio, and multimodal synergy. The policy objective optimizes:
$$\mathcal{J}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{\sum_t M_{i,t}} \sum_{t=1}^{|\tau_i|} M_{i,t} \min\left( \rho_{i,t}(\theta) \hat{A}_i, \mathrm{clip}_{1-\epsilon}^{1+\epsilon}(\rho_{i,t}(\theta)) \hat{A}_i \right) \right]$$
with importance sampling ratio $\rho_{i,t}(\theta)$ and an explicit low-variance KL penalty against the reference model.

## Key Experimental Results

### Main Results
The model is evaluated across seven knowledge-intensive multimodal search benchmarks measuring Pass@1 (%).

| Model | SimpleVQA | VDR | MMSearch | LiveVQA | BrowseComp-VL | FVQA | InfoSeek | Avg |
|---|---|---|---|---|---|---|---|---|
| **Direct Reasoning** | | | | | | | | |
| GPT-4o | 51.7 | 1.7 | 18.7 | 28.1 | 5.5 | 48.0 | 52.9 | 29.5 |
| GPT-5 | 61.6 | 9.8 | 35.1 | 44.4 | 48.6 | 54.4 | 61.7 | 45.1 |
| Gemini-2.5-Pro | 63.0 | 8.0 | 39.8 | 60.3 | 43.1 | 60.7 | 46.9 | 46.0 |
| Qwen3-VL-8B | 47.1 | 2.8 | 11.7 | 23.1 | 24.1 | 24.2 | 23.1 | 22.3 |
| Qwen3-VL-30B-A3B | 53.2 | 3.8 | 18.7 | 42.7 | 29.6 | 34.7 | 26.4 | 29.9 |
| Qwen3-VL-32B | 58.0 | 4.1 | 19.8 | 45.5 | 30.8 | 34.1 | 28.8 | 31.6 |
| **RAG Workflow** | | | | | | | | |
| GPT-4o | 63.6 | 4.5 | 49.1 | 40.1 | 13.4 | 66.3 | 59.5 | 42.4 |
| GPT-5 | 55.9 | 22.3 | 52.6 | 56.0 | 54.9 | 62.6 | 70.6 | 53.6 |
| Qwen3-VL-8B | 62.3 | 7.3 | 47.3 | 39.3 | 29.3 | 53.6 | 46.1 | 40.7 |
| **Agentic Workflow** | | | | | | | | |
| MMSearch-R1-7B | 57.4 | 2.9 | 53.8 | 48.4 | 20.9 | 58.4 | 55.1 | 42.4 |
| SenseNova-MARS-8B | 61.7 | 19.4 | 67.4 | 56.2 | 35.1 | 67.1 | 61.7 | 52.7 |
| Qwen3-VL-8B Agentic | 52.0 | 17.0 | 37.4 | 50.6 | 27.9 | 58.7 | 50.3 | 42.0 |
| **OpenSearch-VL-8B (Ours)** | **71.6** | **20.8** | **64.5** | **59.6** | **37.6** | **71.5** | **70.2** | **56.6** |
| Qwen3-VL-30B-A3B Agentic | 55.1 | 20.2 | 44.2 | 62.0 | 34.1 | 63.0 | 56.2 | 47.8 |
| **OpenSearch-VL-30B-A3B (Ours)** | **74.9** | **33.5** | **68.7** | **67.4** | **41.1** | **73.2** | **72.4** | **61.6** |
| Qwen3-VL-32B Agentic | 58.7 | 23.1 | 53.9 | 45.5 | 35.1 | 61.2 | 58.5 | 48.0 |
| **OpenSearch-VL-32B (Ours)** | **76.2** | **33.8** | **72.3** | **70.5** | **43.8** | **74.7** | **74.8** | **63.7** |

### Ablation Study
Ablations on Qwen3-VL-8B validate the impact of data synthesis stages and RL algorithmic components:

| Configuration / Variant | SimpleVQA | InfoSeek | FVQA | Avg | Delta vs. Baseline |
|---|---|---|---|---|---|
| **(a) SFT Data Pipeline Ablation** | | | | | |
| Full pipeline (Ours) | 66.1 | 62.4 | 65.3 | 64.6 | Baseline |
| w/o source-anchor grounding | 53.6 | 54.5 | 51.2 | 53.1 | -11.5 |
| w/o fuzzy entity rewriting | 51.7 | 56.4 | 54.7 | 54.3 | -10.3 |
| w/o staged filtering | 57.6 | 55.2 | 56.3 | 56.4 | -8.2 |
| w/o enhancement subset | 64.9 | 61.7 | 63.2 | 63.3 | -1.3 |
| **(b) RL Recipe Ablation** | | | | | |
| Qwen3-VL-8B Base Model | 52.0 | 50.3 | 58.7 | 53.7 | - |
| Qwen3-VL-8B + SFT only | 66.1 | 62.4 | 65.3 | 64.6 | +10.9 (vs. Base) |
| + Vanilla GRPO | 68.8 | 66.5 | 67.4 | 67.6 | +3.0 (vs. SFT) |
| + GRPO w/ Hard Masking | 68.3 | 67.9 | 66.9 | 67.7 | +0.1 (vs. Vanilla) |
| + GRPO w/ Fatal Masking only | 69.7 | 68.3 | 69.2 | 69.1 | +1.5 (vs. Vanilla) |
| + Fatal Masking + One-sided Clamp (Ours) | **71.6** | **72.4** | **71.5** | **71.8** | **+4.2 (vs. Vanilla)** |

### Key Findings
- **Shortcut suppression drives the majority of data gains**: Removing source-anchor visual grounding or fuzzy entity rewriting causes massive performance drops of 11.5 and 10.3 points, respectively. This confirms that without deliberate relational decoupling, agents degenerate into single-hop visual lookups rather than multi-hop reasoning.
- **One-sided clamping salvages high-value exploratory prefixes**: While traditional Hard-Masking yields virtually no improvement (+0.1 over Vanilla GRPO), fatal-aware masking paired with one-sided advantage clamping provides a +4.2 point average boost. Group statistics reveal that 8.2% of fatal rollouts possess superior pre-failure reasoning that beats group averages; clamping selectively harvests these constructive gradients while insulating the model from the remaining 91.8% of substandard rollouts.
- **Strong scaling across model capacities**: The open recipe scales smoothly from 8B dense to 30B MoE and 32B dense architectures. OpenSearch-VL-32B achieves an average score of 63.7, comfortably surpassing closed-source commercial engines like GPT-5 (53.6 in RAG mode) and Gemini-2.5-Pro (46.0).

## Highlights & Insights
- **Decoupled Source-Anchor Curation**: Rather than generating VQA queries grounded on the target answer, anchoring the image to the starting node of a Wikipedia path forces the agent to execute a genuine "perceive $\rightarrow$ retrieve $\rightarrow$ verify" multi-hop trajectory.
- **One-Sided Advantage Clamping**: By setting $\hat{A}_i = \max(\widetilde{r}_i, 0)$ on fatal trajectories, the algorithm solves a major theoretical tension in agentic RL: preserving the gradient credit of promising partial exploration while shielding the policy from negative penalties caused by post-failure collapse.
- **Active Perception-and-Repair Loop**: Integrating local image restoration operators (super-resolution, deblurring, perspective rectification) directly into the agent's action space empowers the model to fix degraded visual evidence prior to querying external web tools.

## Limitations & Future Work
- **External Web Tool Stochasticity**: Relying on live remote APIs (Serper, web scrapers) introduces ranking drift and fetch timeouts during RL rollouts, increasing reward variance and highlighting the need for on-policy environment reliability estimation.
- **Proprietary Reward Models**: The process-level reward $r_{\text{query}}$ relies on GPT-5.4/GPT-4o judges, which are computationally expensive and lack fine-grained verification for visual operations (such as Crop coordinates); developing open, multimodal process reward models remains an important next step.
- **Deterministic Reproducibility Hurdles**: Dependence on third-party OCR services and live search prevents exact multi-seed variance reporting; releasing fully offline simulated web environments is desirable for future benchmarking.

## Related Work & Insights
- **vs Search-R1 / MMSearch-R1**: Prior search agents operated primarily over clean text or assumed pristine visual inputs; OpenSearch-VL establishes a unified action space uniting active perceptual restoration with web search and solves cascading failure penalties in agentic RL.
- **vs Vision-DeepResearch**: VDR discards all trajectories experiencing execution errors via hard masking; OpenSearch-VL proves both theoretically and empirically that extracting positive gradients from valid pre-failure prefixes via one-sided clamping delivers superior exploration dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an innovative source-anchor graph curation pipeline and introduces fatal-aware GRPO with one-sided clamping tailored for multi-tool agentic RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 7 multimodal deep search benchmarks on three model architectures with comprehensive data and algorithm ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, rigorous theoretical proofs of gradient dominance, and coherent architectural narratives.
- Value: ⭐⭐⭐⭐⭐ Fully opensources training datasets (36k SFT / 8k RL), tool environment, code, and checkpoints, breaking commercial monopolies in multimodal search agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents](towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents.md)
- [\[NeurIPS 2026\] TRACER: Verifiable Generative Provenance for Multimodal Tool-Using Agents](tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents.md)
- [\[NeurIPS 2026\] MMSkills: Towards Multimodal Skills for General Visual Agents](mmskills_towards_multimodal_skills_for_general_visual_agents.md)
- [\[NeurIPS 2026\] MARS: Harmonizing Multimodal Convergence via Adaptive Rank Search](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mars_harmonizing_multimodal_convergence_via_adaptive_rank_search/)
- [\[NeurIPS 2026\] MiroEval: Benchmarking Multimodal Deep Research Agents in Process and Outcome](miroeval_benchmarking_multimodal_deep_research_agents_in_process_and_outcome.md)

</div>

<!-- RELATED:END -->
