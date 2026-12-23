---
title: >-
  [Paper Note] VideoAgent: All-in-One Framework for Video Understanding and Editing
description: >-
  [EMNLP 2026][Video Understanding][Video Editing] VideoAgent introduces an all-in-one agentic framework for video understanding and editing that couples global-aware shot planning with cross-modal retrieval for coherent storytelling, while adaptively orchestrating over 30 specialized multimodal tools via textual-gradient graph optimization to deliver near-human professional video creation at a 60% reduction in API cost.
tags:
  - "EMNLP 2026"
  - "Video Understanding"
  - "Video Editing"
  - "Agent Orchestration"
  - "Textual Gradient Optimization"
  - "Cross-Modal Retrieval"
date: 2026-12-02
content_hash: cc18595cc0794f7a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/) for clean math rendering, diagrams, and cross-venue search.

# VideoAgent: All-in-One Framework for Video Understanding and Editing

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.949/)  
**Code**: [https://github.com/HKUDS/VideoAgent](https://github.com/HKUDS/VideoAgent)  
**Area**: Video Understanding  
**Keywords**: Video Understanding, Video Editing, Agent Orchestration, Textual Gradient Optimization, Cross-Modal Retrieval  
**Web**: [https://en.papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/](https://en.papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/)  

## TL;DR
VideoAgent introduces an all-in-one agentic framework for video understanding and editing that couples global-aware shot planning with cross-modal retrieval for coherent storytelling, while adaptively orchestrating over 30 specialized multimodal tools via textual-gradient graph optimization to deliver near-human professional video creation at a 60% reduction in API cost.

## Background & Motivation
With the explosive growth of short-form video sharing platforms like YouTube, Bilibili, and TikTok, video editing and creative storytelling have become ubiquitous forms of digital self-expression. However, professional-grade video post-production is an arduous, multi-stage discipline demanding expertise across content digestion, script drafting, audio extraction, musical beat synchronization, semantic clip trimming, and audiovisual alignment. Although recent developments in Large Language Models (LLMs) and Vision-Language Models (VLMs) have enabled agentic pipelines capable of handling individual multimodal tasks, existing systems remain restricted to isolated short-segment processing or fixed, domain-specific utilities, failing to fulfill end-to-end creative production needs.

Developing a fully automated, product-level video creation system faces two fundamental hurdles. First, conventional methods suffer from an absence of long-form narrative planning and global context comprehension: video editing is intrinsically a top-down artistic endeavor rather than a mechanical sequence of clip concatenations. Crafting a movie teaser, dynamic highlight reel, or commentary video requires comprehensive awareness of extensive raw footage to establish emotional beats and narrative progression, followed by precise temporal trimming aligned with audio rhythms. Second, orchestrating multimodal editing tools poses extreme technical complexity: production pipelines integrate heterogeneous tools ranging from low-level signal processing (e.g., loudness normalization, beat detection, audio source separation) to high-level generative modules (e.g., zero-shot voice cloning, crosstalk rewriting, lip synchronization). Standard single-pass directed acyclic graph (DAG) generation by LLMs consistently fails when dealing with tens of tools due to circular dependencies, disconnected subgraphs, and mismatched parameter schemas.

To conquer these challenges, the core idea of this paper is to **unify top-down global-aware shot creation and textual-gradient graph optimization within an all-in-one agentic architecture, VideoAgent, coordinating over thirty specialized multimodal tool agents for end-to-end video understanding and editing**. By leveraging global visual summaries to anchor storyboard planning alongside iterative natural language feedback gradients to correct workflow topologies, VideoAgent bridges the gap between mass creative demand and technical production barriers.

## Method

### Overall Architecture
VideoAgent formalizes the automated video editing process as a mapping function $f: (I, \mathcal{M}) \to \mathcal{V} = (v_1, v_2, \dots, v_{|\mathcal{V}|})$, where $I$ represents a natural language creation instruction, $\mathcal{M} = \{m_1, \dots, m_{|\mathcal{M}|}\}$ is a repository of raw multimodal media (video files, background soundtracks, reference scripts), and $\mathcal{V}$ is the temporally aligned output sequence of coherent video shots. The framework operates along two intertwined workflows: first, an **intent-parsed multi-agent orchestration engine** optimizes a directed acyclic graph of tool agents via textual gradients to guarantee syntactic and semantic validity; second, an **automated video shot creation engine** executes global-aware narrative planning, cross-modal video segment retrieval, and VLM-driven fine-grained temporal trimming to assemble the final synchronized media.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    UserReq["User Instruction I + Multimodal Materials M"] --> IntentNode["Intent Parsing & Tool Filtering<br/>Extract intent set T and prune candidate agents"]
    IntentNode --> GraphInit["Construct Initial Candidate Graph G"]
    
    subgraph OptimizationLoop ["Textual-Gradient Graph Optimization"]
        direction TB
        GraphEval["Multidimensional Graph Quality Assessment Q<br/>Compute structural loss L_struct and alignment loss L_align"] --> GradSynth["Textual Gradient Synthesis<br/>LLM diagnoses cycles, disconnections, and schema mismatches"]
        GradSynth --> GraphUpdate["Graph Transformation & Refinement<br/>Add/prune nodes, rewire dependency edges, reorder stages"]
        GraphUpdate --> ConditionCheck{"Termination Condition Met?<br/>Zero losses or max iteration T_max"}
        ConditionCheck -- Unconverged --> GraphEval
    end
    
    GraphInit --> GraphEval
    ConditionCheck -- Converged to G* --> WorkflowExec["Workflow Execution Engine<br/>Dispatch 30+ visual, audio, and synthesis agents"]
    
    subgraph ShotCreation ["Global-Aware Shot Creation & Trimming"]
        direction TB
        ShotPlanning["Global-Aware Shot Planning<br/>Extract keyframes, form summary C, generate storyboards S"] --> CrossModalRetrieval["Cross-Modal Segment Retrieval<br/>ImageBind/CLIP embedding cosine similarity matching"]
        CrossModalRetrieval --> AdaptiveTrimming["Fine-Grained VLM Temporal Trimming<br/>Select start/end timestamps via MiniCPM-V matching beat/speech"]
    end
    
    WorkflowExec --> ShotPlanning
    AdaptiveTrimming --> FinalVideo["Final Edited Video V<br/>Audio-visual sync, rhythm alignment, and effect integration"]
```

### Key Designs

**1. Global-Aware Shot Planning and Fine-Grained Temporal Trimming: Ensuring Narrative Coherence and Rhythm Alignment**
To avoid disjointed video editing caused by local heuristic retrieval, VideoAgent implements a top-down two-step planning mechanism. First, keyframes $K(m_i)$ are extracted from all raw video segments and captioned via a VLM as $c_i = \mathcal{C}(K(m_i))$, which are then condensed by an LLM into a unified visual context summary $C = \text{LLM}(\{c_i\})$. Second, the shot planning agent conditions on user instruction $I$ and global visual context $C$ to produce a structured storyboard sequence $\mathcal{S} = (s_1, \dots, s_{|\mathcal{V}|}) = \text{SP}(I, C, |\mathcal{V}|)$. Next, cross-modal representation encoders (ImageBind / CLIP) map each storyboard text $s_i$ and candidate keyframes into a shared vector space, retrieving the optimal material index via cosine similarity:
$$r_i = \arg\max_j \cos\left(E(K(m_j)), E(s_i)\right)$$
To overcome the limitations of rigid, fixed-length clip chopping that ruins musical tempo or voiceover timing, a fine-grained video trimming agent prompts a VLM (MiniCPM-V) with the retrieved segment $m_{r_i}$, the storyboard $s_i$, and the target duration $t_{i+1}-t_i$ to output exact boundary timestamps $[t_{\text{start}}^i, t_{\text{end}}^i] = \text{VLM}(m_{r_i}, s_i, t_{i+1}-t_i)$, ensuring sub-second audiovisual coherence.

**2. Textual-Gradient Graph Optimization: Resolving Orchestration Deadlocks and Broken Pipelines**
Conventional agentic systems rely on single-pass graph generation, which frequently fails when coordinating multi-stage tools due to cycles, unreachable nodes, and schema violations. VideoAgent recasts agent graph synthesis into an iterative combinatorial optimization problem guided by natural language gradients. The overall objective minimizes structural invalidity and semantic misalignment:
$$G^* = \arg\min_{G \in \mathcal{G}} \left[ \mathcal{L}_{\text{struct}}(G) + \lambda \mathcal{L}_{\text{align}}(G, I) \right]$$
The structural loss penalizes cyclic graphs and disconnected fragments:
$$\mathcal{L}_{\text{struct}}(G) = \alpha (1 - \tau(G)) + \beta \frac{|\Gamma(G)| - 1}{|A|}$$
where $\tau(G) \in \{0, 1\}$ is an acyclicity indicator, $\Gamma(G)$ is the set of connected components, and $|A|$ is the active node count. At iteration $t$, the system computes quality metrics $Q^{(t)} = (\tau, \kappa, \chi)$, evaluating acyclicity $\tau$, intent coverage $\kappa(T)$, and pairwise parameter compatibility $\chi$. An LLM functions as a textual gradient synthesizer: conditioning on $G^{(t)}$, $Q^{(t)}$, instruction $I$, intent set $T$, and agent interface metadata $A$, it reasons symbolically to produce textual gradient directions $\nabla_{\text{text}}^G \mathcal{L}$, dictating edge rewiring, missing node insertions, or parameter re-routing until convergence.

**3. Decoupled Intent Parsing and Comprehensive Multimodal Agent Library: Balancing Expressivity and Efficiency**
Presenting all 30+ complex tool specifications simultaneously to an LLM induces severe context bloat and catastrophic hallucination. VideoAgent decouples orchestration into a prerequisite intent parsing stage that decomposes natural language instructions into canonical atomic intents $T$, pruning the candidate pool before graph synthesis. The underlying agent library integrates four functional clusters:
- **Audio Preprocessing & Signal Analysis**: `AudioExtractor` and `Merge` (FFmpeg-based conversion and muxing), `RhythmDetector` (librosa/scipy RMS peak detection and temporal cut point generation), `LoudnessNormalizer`, `Resampler`, and `Separator` (Fast Audio Processing / FAP vocal-instrumental separation);
- **Speech Generation & Voice Adaptation**: `VoiceGenerator` (CosyVoice2 zero-shot timbre cloning), `TTSInfer` (three-stage Fish-Speech VQGAN pipeline for meme/humor voice cloning), `TTSReplace` (seamless segment-level audio-video synchronization), and `TTSSlicer`;
- **Cross-Lingual & Creative Adaptation**: `CrossTalkAdapter` / `CrossTalkSynth` (traditional Chinese xiangsheng dialogue formatting and dual-speaker synthesis), `StandUpAdapter` / `StandUpSynth` (stand-up comedy pacing and audience reaction integration), and `SVCAdapter` / `SVCAnalyst` (MIDI parsing and singing voice conversion via DiffSinger / Seed-VC);
- **Visual Editing & Pipeline Assembly**: `VideoPreloader` (directory setup and VideoRAG vector indexing), `VideoSearcher` (semantic clip search), `VideoEditor` (VLM-based scene matching, audio compositing, and final video rendering), along with `FaceSwapping` (Viggle AI) and `LipSynchronization` (Kling AI).

### A Worked Example
Consider creating a rhythm-synced movie montage for *Spider-Man: Across the Spider-Verse* set to the high-tempo song *Last Day*:
1. **Intent Parsing & Pruning**: The user instruction requests beat-matched cutting of Spider-Gwen action scenes. Intent parsing identifies required intents $T = \{\text{audio extraction, rhythm analysis, global storyboard planning, visual retrieval, video editing}\}$, filtering the 30+ tool library down to `AudioExtractor`, `RhythmDetector`, `RhythmContentGenerator`, and `VideoEditor`, filtering out irrelevant xiangsheng and karaoke agents;
2. **Initial Graph Inspection & Textual Gradient Feedback**: The first generated DAG routes the extracted audio solely to `RhythmDetector`, leaving the downstream `VideoEditor` without an audio track to multiplex. The graph quality evaluator detects this missing dependency and produces the textual gradient: "*VideoEditor requires audio_path to multiplex final sound, but no incoming edge is provided; split user_audio_path to both RhythmDetector and VideoEditor*". The graph is modified accordingly;
3. **Rhythm Analysis & Global Storyboard Synthesis**: `RhythmDetector` computes RMS energy curves and identifies 10 major beat drops; `RhythmContentGenerator` scans the keyframe caption bank to generate 10 contextual storyboards (e.g., Gwen playing drums, swinging through neon skylines, diving from a crane);
4. **Fine-Grained Trimming & Assembly**: `VideoEditor` retrieves candidate clips via ImageBind similarity and prompts MiniCPM-V to locate optimal sub-second action peaks within each clip matching the duration between adjacent musical beats (e.g., 2.3 seconds), exporting a polished 48-second beat-synced montage.

## Key Experimental Results

### Main Results
The authors evaluate VideoAgent on **VideoEdit** (a newly constructed benchmark of 2,000 real-world creator tasks collected from Bilibili weekly top-20 charts, covering 31 agents and 187 workflow templates) and **Shot2Story** (599 queries across 100 long videos).

On the VideoEdit workflow orchestration benchmark, VideoAgent consistently outperforms all agentic baselines across multiple foundational LLM backbones (Table 1):

| Backbone Model | Orchestration Method | Audio Task SR | Video Task SR |
| :--- | :--- | :---: | :---: |
| **Claude-Sonnet-3.7** | CoT | 0.80 | 0.72 |
| | LLM Debate | 0.67 | 0.66 |
| | Step Back | 0.68 | 0.77 |
| | GPTSwarm | 0.68 | 0.86 |
| | GraphCounselor | 0.85 | 0.81 |
| | **VideoAgent (Ours)** | **0.95 ± 0.03** | **0.93 ± 0.02** |
| **Claude-Sonnet-4** | CoT | 0.78 | 0.77 |
| | GraphCounselor | 0.83 | 0.82 |
| | **VideoAgent (Ours)** | **0.93 ± 0.02** | **0.87 ± 0.01** |
| **GPT-4o** | CoT | 0.68 | 0.65 |
| | Intelligent Go-Explore | 0.88 | 0.86 |
| | GraphCounselor | 0.86 | 0.84 |
| | **VideoAgent (Ours)** | **0.90 ± 0.02** | **0.88 ± 0.01** |
| **DeepSeek-v3** | CoT | 0.69 | 0.65 |
| | GraphCounselor | 0.82 | 0.84 |
| | **VideoAgent (Ours)** | **0.92 ± 0.02** | **0.89 ± 0.02** |

On the Shot2Story retrieval and understanding benchmark, VideoAgent's global shot planning substantially improves foundational multimodal models while slashing API costs (Table 2):

| Method | Recall@1 (%) | Embedding Match EM (%) | Temporal IoU (%) | API Cost ($) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GPT-4o Baseline | 31.22 | 27.64 | 18.53 | 0.253 | 43 |
| **Ours-GPT-4o** | **48.85** | **28.26** | **26.99** | **0.099** | **36** |
| Claude-Sonnet-3.7 Baseline | 46.03 | 27.95 | 23.91 | 0.374 | 43 |
| **Ours-Claude-Sonnet-3.7** | **44.27** | **28.18** | **24.81** | **0.147** | **37** |
| Gemini-2.5-flash Baseline | 30.04 | 28.04 | 16.69 | 0.070 | 39 |
| **Ours-Gemini-2.5-flash** | **44.93** | **28.25** | **25.07** | **0.028** | **36** |
| VideoRAG | 31.03 | 15.84 | 14.35 | 0.100 | 67 |
| TeaserGen | 41.88 | 27.62 | 20.91 | 0.079 | 25 |
| VideoMind-7B | 38.26 | 27.75 | 19.67 | - | 21 |
| Qwen-2.5-VL-72B-Instruct | 18.89 | 27.99 | 10.51 | - | 35 |

### Ablation Study
The authors evaluate the impact of intent parsing (-I), gradient graph optimization (-G), joint ablation (-IG), and the removal of key functional agents (LoudnessNormalizer -LN, AudioExtractor -AE, StandUpSynth -SS) across audio and video tasks (Table 3):

| Configuration | Claude-3.7 Audio SR / Cost($) | Claude-3.7 Video SR / Cost($) | GPT-4o Audio SR / Cost($) | GPT-4o Video SR / Cost($) |
| :--- | :---: | :---: | :---: | :---: |
| **Full VideoAgent (Origin)** | **0.95 / 0.09** | **0.93 / 0.05** | **0.90 / 0.11** | **0.88 / 0.10** |
| w/o Intent Parsing (-I) | 0.96 / 0.15 | 0.95 / 0.19 | 0.91 / 0.15 | 0.85 / 0.17 |
| w/o Graph Optimization (-G) | 0.70 / 0.08 | 0.69 / 0.12 | 0.50 / 0.11 | 0.68 / 0.09 |
| w/o Both (-IG) | 0.58 / 0.22 | 0.66 / 0.11 | 0.46 / 0.21 | 0.66 / 0.13 |
| Ablate Core Node LN (-LN) | 0.84 / 0.10 | 0.82 / 0.03 | 0.79 / 0.08 | 0.77 / 0.12 |
| Ablate Core Node AE (-AE) | 0.65 / 0.08 | 0.80 / 0.07 | 0.72 / 0.06 | 0.83 / 0.09 |
| Ablate Core Node SS (-SS) | 0.04 / 0.11 | 0.05 / 0.03 | 0.05 / 0.08 | 0.04 / 0.11 |

In human evaluation (54 participants rating 18 comparison pairs across consistency, scene diversity, and audio quality on a 1-5 scale), VideoAgent attains an overall score of 3.6 (95% CI [3.56, 3.73]), substantially outperforming FunClip (1.6), Director (1.7), NarratoAI (1.7), and NotebookLM (2.1), while approaching human handiwork (4.0). Notably, VideoAgent's audio quality score (4.1) slightly surpasses human handiwork (4.0).

### Key Findings
- **Graph optimization is the linchpin of workflow executability**: Removing gradient-based graph refinement (-G) precipitates a steep decline in success rate from >90% down to 50%~70%, demonstrating that single-pass prompting is fundamentally brittle when assembling complex multi-agent pipelines with data-flow dependencies.
- **Intent parsing functions as a vital cost governor**: While removing intent parsing (-I) has negligible impact on success rates, it increases API token expenditure by 60%~100% (e.g., Claude-3.7 video task cost surges from $0.05 to $0.19), highlighting the critical role of candidate pruning in production deployments.
- **Global narrative planning drives retrieval precision**: Direct query retrieval without top-down shot planning results in severe performance drops across Recall and IoU; the structured storyboard representation allows GPT-4o to achieve a 17.63% absolute gain in Recall@1 while consuming 60% fewer API tokens.

## Highlights & Insights
- **Symbolic Optimization via Textual Gradients**: The formulation maps combinatorial graph defects (cycles, disconnected components, type mismatches) into natural language critiques, treating the LLM as an intuitive symbolic optimizer over discrete topologies without requiring complex reinforcement learning architectures.
- **Hierarchical Decoupling of Semantic Story and Signal Rhythm**: By dividing video editing into high-level textual storyboard generation and low-level signal processing (RMS peak detection and VLM boundary search), the framework achieves sub-second temporal precision that purely visual or textual models cannot reach alone.
- **Production-Ready Multi-Agent Tool Integration**: VideoAgent unifies 30+ disparate tools—bridging low-level signal processing libraries (FFmpeg, librosa, FAP), advanced generative deep models (CosyVoice2, Fish-Speech, DiffSinger), and commercial video APIs (Viggle, Kling)—into a cohesive open-source ecosystem.

## Limitations & Future Work
- **Reliance on Retrieval vs. Generative In-Filling**: VideoAgent's shot creation relies on existing footage in the material repository. When suitable source shots are missing, the system cannot synthetically hallucinate new video frames; integrating controllable text-to-video (T2V) diffusion models is an essential next step.
- **Subtleties of Cultural Humor and Pacing**: While the system executes structural transformations for memes and crosstalk, subtle artistic elements—such as comic timing, awkward pauses, and nuanced voice intonations—still trail elite human creators by 4% to 15%.
- **Runtime Bottlenecks in Long-Form Video Understanding**: For extended source footage (e.g., full-length movies), dense feature indexing and cross-modal retrieval consume over 90% of the total processing time (e.g., 127 minutes for a 110-minute source film), underscoring the need for hierarchical video indexing.

## Related Work & Insights
- **vs VideoRAG / Deep Video Discovery**: VideoRAG and DVD concentrate on answering questions or locating single events across long videos, lacking downstream multi-track editing, audio synthesis, and clip reassembly capabilities. VideoAgent repurposes retrieval to serve creative storyboard execution.
- **vs GPTSwarm / GraphCounselor**: Existing agentic graph optimizers focus primarily on textual reasoning, code generation, or symbolic math, which lack awareness of media processing artifacts (sampling rates, video codecs, audio decibel levels). VideoAgent pioneers domain-specific structural constraints and parameter schemas tailored for multimedia production.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Combines textual-gradient graph optimization with global narrative shot planning for end-to-end multimodal video editing)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Constructed 2,000-instance VideoEdit benchmark, paired with Shot2Story retrieval tests, ablation studies, latency profiling, and a 54-annotator human study)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear problem formalization, rigorous loss definitions, and exhaustive appendix documentation of all 30+ tool agents)
- Value: ⭐⭐⭐⭐⭐ (High open-source utility for democratizing automated video content creation across multiple diverse genres)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] One-Shot Flow, Any-Time Frame: A Bidirectional Warping Framework for Event-Based Video Frame Interpolation](../../CVPR2026/video_understanding/one-shot_flow_any-time_frame_a_bidirectional_warping_framework_for_event-based_v.md)
- [\[CVPR 2026\] AutoCut: End-to-end Advertisement Video Editing Based on Multimodal Discretization and Controllable Generation](../../CVPR2026/video_understanding/autocut_end-to-end_advertisement_video_editing_based_on_multimodal_discretizatio.md)
- [\[ICML 2026\] SkelHCC: A Hyperbolic CLIP-Driven Cache Adaptation Framework for Skeleton-based One-Shot Action Recognition](../../ICML2026/video_understanding/skelhcc_a_hyperbolic_clip-driven_cache_adaptation_framework_for_skeleton-based_o.md)

</div>

<!-- RELATED:END -->
