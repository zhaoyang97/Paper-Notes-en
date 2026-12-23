---
title: >-
  [Paper Note] RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents
description: >-
  [ICLR 2027][LLM Agent][Parametric Memory] RPMem compiles sessions into model-independent latent memory, consolidates them via a recurrent gate, and decodes LoRA adapters for frozen backbones, reaching 85.52% on PERMA with Qwen3-8B.
tags:
  - ICLR 2027
  - LLM Agent
  - Parametric Memory
  - Long-Term Memory
  - Cross-Session Consolidation
date: 2026-12-19
content_hash: d793486ba5a98a6e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age/) for clean math rendering, diagrams, and cross-venue search.

# RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2609.23466](https://arxiv.org/abs/2609.23466)  
**OpenReview**: [https://openreview.net/forum?id=AULx4qdRPs](https://openreview.net/forum?id=AULx4qdRPs)  
**Code**: [https://github.com/Quark-Medical/rpmem/tree/main](https://github.com/Quark-Medical/rpmem/tree/main)  
**Area**: LLM Agent  
**Keywords**: parametric memory, long-term memory, cross-session consolidation, recurrent gating, lifecycle independence  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age/](https://en.papernotes.org/ICLR2027/llm_agent/rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age/)  

## TL;DR
RPMem compiles each interaction session in a single forward pass into a fixed-shape, model-independent latent memory, integrates it across sessions via a task-trained recurrent gate, and decodes the consolidated state into LoRA adapters for a frozen backbone—achieving 85.52% on PERMA with Qwen3-8B (+5.32 pp over Metis-9B and +12.98 pp over Full Context) while enabling memory reuse across backbone replacements.

## Background & Motivation
Long-running LLM agents must maintain continuity across multiple interaction sessions and task episodes. Dominant text-based memory systems—such as Mem0, LightMem, A-MEM, and Memory-R1—store past interactions as external textual records and retrieve relevant entries into the prompt at query time. While explicit records are inspectable and valuable for source attribution, relying on them forces the agent to repeatedly retrieve, reconstruct, and reason over historical text inside a finite context window, making long-horizon accuracy and inference latency increasingly constrained by retrieval quality and context length.

Parametric memory encodes experience directly into model computation without consuming input tokens, yet deploying it in long-lived agents faces three barriers. First, gradient-based online writers (such as PAM, TMEM, and SELF-PARAM) incur expensive backpropagation on every update. Second, single-pass context-to-LoRA hypernetworks (such as Doc-to-LoRA and SHINE) avoid online gradients but emit static per-session snapshots with no mechanism for incremental cross-session evolution or revision. Third, architecture-native memory models (such as MEMORYLLM, M+, and Metis) support forward-only updates inside the backbone, but tightly couple memory dimensions and read/write projections to one specific model architecture; when a deployed serving model is upgraded or replaced, accumulated user memory becomes unusable. The authors formalize this missing capability as **lifecycle independence**: preserving and continuing to evolve accumulated parametric memory across serving-backbone replacements.

This paper separates session encoding and cross-session memory evolution from the serving backbone altogether, leaving only the final latent-to-adapter mapping specific to the active model. **Core idea: use a two-stage decoupled architecture that first compiles individual sessions via forward-KL distribution matching into a shared, model-independent latent memory space, then selectively integrates memories across sessions with a lightweight coordinate-wise recurrent gate under task supervision, and finally decodes the fixed-size state into LoRA parameters through a replaceable backbone-specific decoder.**

## Method

### Overall Architecture
RPMem processes an ordered stream of bounded sessions to maintain a fixed-size persistent latent state without reprocessing prior sessions or injecting historical text at query time. The pipeline flows through three modules—session encoding, recurrent consolidation, and backbone-specific decoding—trained offline in two decoupled stages and deployed completely frozen. Stage 1 trains the single-session memory compiler to compress variable-length sessions into fixed-shape latent memories and decode them into behaviorally equivalent LoRA adapters. Stage 2 freezes the compiler and backbone, optimizing only a compact recurrent gate on downstream supervision to learn selective retention and updating. At deployment, incoming sessions update the latent state through forward computation alone, queries decode the state into LoRA adapters for the frozen backbone, and replacing the serving model requires adapting only a new decoder while preserving the accumulated memory and gate.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Incoming session stream c_1 ... c_T"] --> B["Single-Session Memory Compilation<br/>Frozen ModernBERT + Perceiver resampler"]
    B --> C["Fixed-shape latent session memory q_t"]
    C --> D["Cross-Session Recurrent Consolidation<br/>Coordinate-wise gate fusing h_{t-1} and q_t"]
    D -->|Update persistent state| E["Fixed-size accumulated memory h_t"]
    E -->|Next session arrives| D
    E --> F["Backbone-Specific LoRA Decoding & Lifecycle Decoupling<br/>Map h_t to target backbone LoRA factors"]
    F --> G["Frozen backbone answers query x<br/>Backbone swap adapts decoder only"]
```

### Key Designs

**1. Single-Session Memory Compilation: compressing variable-length sessions into a model-independent latent tensor via forward-KL alignment**

To eliminate online gradient updates and detach stored memory from any single LLM's hidden space, RPMem builds its session encoder from a frozen context encoder paired with a trainable Perceiver-based resampler. Each session (segmented at a 4,096-token budget with one overlapping event when oversized) is encoded by a frozen ModernBERT-base model at evenly spaced depths, and the shared-parameter Perceiver resampler compresses each depth's token features into a fixed-shape tensor $q_t \in \mathbb{R}^{L \times M \times r \times d}$ (for Qwen3-8B: $L=36$ layers, $M=1$ target module `down_proj`, LoRA rank $r=8$, latent width $d=512$). Because the context encoder stays frozen and the output shape is invariant to session length, every session lands in the same stable latent memory space.

To ensure that decoding $q_t$ reproduces the behavioral effect of placing the raw session in context, RPMem constructs 10 evidence-grounded query–response pairs per training session and aligns the next-token distribution of the adapter-conditioned backbone (without session text) to that of the same frozen backbone reading the session text directly. Along each fixed reference response prefix, the loss retains the top-$K$ ($K=32$) tokens under the context-conditioned distribution $S_{i,j}$ and aggregates all remaining vocabulary probability into a single tail mass $\tau$, minimizing token-level forward KL:

$$\ell_{i,j} = \sum_{v \in S_{i,j}} p^{\mathrm{ctx}}_{i,j}(v)\log\frac{p^{\mathrm{ctx}}_{i,j}(v)}{p^{\mathrm{mem}}_{i,j}(v)} + \tau^{\mathrm{ctx}}_{i,j}\log\frac{\tau^{\mathrm{ctx}}_{i,j}}{\tau^{\mathrm{mem}}_{i,j}}$$

Ablations confirm that fixed-trajectory forward KL outperforms hard-label SFT by 24.31 pp and Top-$K$ cross-entropy without tail mass by 7.86 pp, while allowing offline caching of reference distributions so training avoids expensive online teacher scoring.

**2. Cross-Session Recurrent Consolidation: learning coordinate-wise retention and revision within fixed capacity**

Compiling sessions independently leaves open how to combine them over time: concatenating session LoRA ranks grows memory linearly and collapses accuracy to 13.84%, whereas uniform averaging or keeping only the latest session cannot distinguish enduring preferences from transient noise. RPMem introduces a lightweight recurrent consolidation gate operating directly in the shared latent space. The first session initializes the state as $h_1 = q_1$; for every subsequent session $t \ge 2$, the gate concatenates the prior state and incoming session along the latent dimension, computes a coordinate-wise retention tensor $z_t$, and forms a convex combination:

$$z_t = \sigma\!\left([h_{t-1};\, q_t] W_g + b_g\right), \qquad h_t = z_t \odot h_{t-1} + (1 - z_t) \odot q_t$$

The gate parameters $W_g \in \mathbb{R}^{2d \times d}$ and $b_g \in \mathbb{R}^{d}$ are shared across all layers, module types, and rank indices, totaling only $2d^2 + d = 524,800$ parameters (~2.0 MiB) independent of backbone depth or rank. Trained in Stage 2 with downstream task supervision (answer-label cross-entropy) backpropagated through the frozen decoder and backbone, the coordinate-wise gate spontaneously acquires structured memory dynamics: domain-emergence events produce markedly stronger writes than supplements, same-domain updates overwrite prior same-domain traces while preserving cross-domain memories, and emergence sources retain a $6.64\times$ survival advantage after 60 subsequent updates.

**3. Backbone-Specific LoRA Decoding & Lifecycle Decoupling: reusing accumulated memory across model swaps by adapting only the decoder**

To break lifecycle coupling between persistent memory and the serving LLM, RPMem isolates the mapping from latent memory $h_t$ to concrete weight updates $\Lambda_t = \{A_{t,\ell,m}, B_{t,\ell,m}\}$ inside a model-specific decoder $D_\beta$. For each layer, the decoder passes latent vectors through four layer-specific residual MLP blocks, applies Euclidean normalization, projects and splits them into down- and up-projection LoRA factors, and appends a history-independent shared head-bias block $(A_0, B_0)$ scaled by $\gamma=32$ onto the frozen backbone's `down_proj` weights (or the always-active shared expert's `down_proj` for MoE backbones such as Qwen3.5-35B-A3B).

When the serving backbone is replaced by a new model $f_{\theta'}$, the frozen context encoder, Perceiver resampler, accumulated user states $h_T$, and learned consolidation gate all remain untouched. Only a new target decoder $D_{\beta'}$ is trained via the same single-session forward-KL objective against the target backbone's reference distributions. Once adapted, $D_{\beta'}$ immediately decodes existing $h_T$ into compatible LoRA factors for $f_{\theta'}$, and subsequent sessions continue updating the same latent memory with the existing gate.

### A Worked Example
Consider a personalized agent serving a user across 64 sessions. When session 1 arrives, the frozen ModernBERT-base encoder and Perceiver resampler compile it into a $36 \times 1 \times 8 \times 512$ tensor $q_1$ that initializes the user's persistent state $h_1 = q_1$ (36.56 MiB per user). Each subsequent session $c_t$ is encoded in one forward pass and fused into $h_t$ via the 524,800-parameter gate, taking 0.043 seconds per update at 64 sessions. At query time, zero historical tokens are prepended to the prompt; $D_\beta(h_T)$ materializes a rank-16 adapter (8 dynamic + 8 shared bias components) on frozen Qwen3-8B, cutting mean forward latency on ~32K-token PersonaMem-v2 histories from 4.287 seconds (Full Context) to 0.055 seconds (~78× faster). If the serving model is swapped mid-history from Qwen3-4B to Qwen3-8B, switching only the backbone and adapted decoder while retaining $h_T$ and the source gate sustains 85.37% accuracy on PERMA Noisy SD without replaying earlier sessions.

### Loss & Training
Stage 1 (Single-Session Compilation) trains the Perceiver resampler and decoder on a frozen corpus of 671,030 sessions (~525.9M context tokens: 35% UltraChat-200k, 25% task/tool dialogues, 20% SWE-Zero coding trajectories, 20% D2L synthetic QA), using 8 training QA pairs per session across 664,128 training sessions. It minimizes forward KL plus mean absolute LoRA-factor regularization $\mathcal{L}_{\mathrm{comp}} = \mathbb{E}_c[\mathcal{L}_{\mathrm{FKL}}(c) + \lambda \mathcal{R}_1(c)]$ ($\lambda=0.01$) with AdamW (lr $4\times 10^{-5}$, global batch 64, 5 passes / 51,885 updates, ~338 GPU-hours). Cross-backbone decoder transfer runs for a single pass (10,377 updates).

Stage 2 (Cross-Session Consolidation) freezes all modules except the recurrent gate $\psi=\{W_g, b_g\}$ (initialized with $W_g=0, b_g=-2.0$), optimizing downstream answer-label cross-entropy $\mathcal{L}_{\mathrm{con}}(\psi)$ with AdamW (lr $10^{-3}$, weight decay 0.01, gradient clipping 1.0, batch size 1, 5 epochs). Because compiled session tensors $q_t$ are precomputed and cached, a representative PERMA fold (630 examples, 3,150 updates) finishes in 13.0 minutes on a single GPU.

## Key Experimental Results

### Main Results
Accuracy (%) across PERMA (four core settings and macro-average), PersonaMem-v2 (32K histories), and PrefEval (10, 70, and 300 intervening turns). All methods except the released Metis-9B (Qwen3.5-9B backbone) use Qwen3-8B in non-thinking mode:

| Type | Method | PERMA SD-C | PERMA SD-N | PERMA MD-C | PERMA MD-N | PERMA Core | PersonaMem-v2 Overall | PersonaMem-v2 Self | PersonaMem-v2 Current | PrefEval 10 | PrefEval 70 | PrefEval 300 |
|------|--------|------------|------------|------------|------------|------------|-----------------------|--------------------|-----------------------|-------------|-------------|--------------|
| Reference | No Context | 66.73 | 66.73 | 54.60 | 54.60 | 60.66 | 25.74 | 25.28 | 25.42 | 36.67 | 39.82 | 39.07 |
| Reference | Gold State | 72.70 | 72.23 | 66.06 | 65.47 | 69.12 | 57.90 | 64.05 | 69.16 | 80.18 | 80.74 | 80.00 |
| Textual | Rolling Summary | 39.57 | 40.27 | 23.34 | 27.41 | 32.65 | 26.58 | 25.46 | 25.32 | 44.26 | 45.19 | 45.19 |
| Textual | LightMem | 56.63 | 56.20 | 40.72 | 40.20 | 48.44 | 30.46 | 31.42 | 34.51 | **81.30** | **79.07** | 73.52 |
| Textual | Mem0 | 57.57 | 58.57 | 41.03 | 42.10 | 49.82 | 30.02 | 30.26 | 31.90 | 73.15 | 65.19 | 61.67 |
| Textual | RAG (BGE-M3) | 63.00 | 62.53 | 49.16 | 47.46 | 55.54 | 30.32 | 31.13 | 31.70 | 59.26 | 54.63 | 50.74 |
| Textual | Full Context | 76.47 | 73.03 | 70.72 | 69.95 | 72.54 | 31.10 | 32.72 | 33.97 | 60.00 | 45.00 | 40.56 |
| Parametric | SFT | 78.00 | 71.47 | 49.30 | 42.61 | 60.35 | 31.64 | 33.65 | 35.47 | 57.22 | 40.00 | 38.15 |
| Parametric | Metis-9B | 80.87 | 80.47 | **80.17** | 79.29 | 80.20 | 29.64 | 30.24 | 31.32 | 43.89 | 39.07 | 39.82 |
| Parametric | **RPMem (Ours)** | **90.57** | **91.20** | 79.67 | **80.62** | **85.52** | **40.22** | **43.61** | **47.28** | 69.81 | 72.41 | **74.81** |

Under a matched Qwen3.5-9B backbone, RPMem reaches **94.55%** PERMA Core Avg, beating Metis-9B (80.20%) by 14.35 pp. Even when adapting Metis-9B's native Memory Writer with a comparable parameter budget (507,920 parameters) on PERMA Noisy SD, Metis improves only from 80.47% to 87.00%, still trailing RPMem (96.50%) by 9.50 pp.

### Ablation Study
Ablations on PERMA with Qwen3-8B isolating the single-session compilation objective and cross-session consolidation rule (accuracy, %):

| Dimension | Config | Core SD | Core MD | Core Avg. | Note |
|-----------|--------|---------|---------|-----------|------|
| Compilation | Compiler SFT | 72.20 | 50.23 | 61.21 | Hard-label supervision drops 24.31 pp vs. Fixed FKL |
| Compilation | Sampled RKL (top-$K$) | 74.08 | 59.73 | 66.91 | Reverse KL on sampled trajectories degrades sharply |
| Compilation | Sampled RKL (K3) | 70.82 | 63.22 | 67.02 | Single-sample K3 estimator similarly underperforms |
| Compilation | Top-$K$ CE | 82.99 | 72.34 | 77.66 | Dropping tail probability mass loses 7.86 pp |
| Compilation | Sampled FKL | 88.37 | 79.14 | 83.75 | Slightly lower accuracy at ~15.6× higher compute cost |
| Compilation | **Fixed FKL (Ours)** | **90.89** | **80.15** | **85.52** | Best accuracy and lowest training cost among KL variants |
| Consolidation | Rank concatenation | 14.97 | 12.71 | 13.84 | Unnormalized adapter stacking collapses accuracy |
| Consolidation | Latent averaging | 62.40 | 28.64 | 45.52 | Uniform mean struggles severely on multi-domain histories |
| Consolidation | Latest Session | 67.72 | 39.40 | 53.56 | Discards earlier cross-session preferences |
| Consolidation | Factor averaging | 69.44 | 38.99 | 54.21 | Strongest fixed aggregation rule |
| Consolidation | **Learned gate (Ours)** | **90.89** | **80.15** | **85.52** | Coordinate-wise gate beats best fixed rule by 31.31 pp |

Streaming deployment efficiency at 64 accumulated sessions (with growth measured relative to 1 session) and general-capability retention on Qwen3-8B:

| Method | Update Time (s) | Time Growth | Persistent Size (MiB) | Size Growth | Hist. Query Tokens | MMLU / GSM8K / IFEval (%) |
|--------|-----------------|-------------|-----------------------|-------------|--------------------|---------------------------|
| Base LLM | – | – | – | – | – | 71.96 / 75.21 / 81.70 |
| Full Context | – | – | 0.138 | 78.09× | 28,498.4 | – |
| Mem0 | 12.554 | 1.10× | 20.041 | 62.11× | 441.7 | – |
| Adapter rank concat. | 0.948 | 29.46× | 183.738 | 5.10× | 0 | – |
| **RPMem (Ours)** | **0.043** | **1.03×** | **36.562** | **1.00×** | **0** | 70.13 / 73.78 / 77.89 |

### Key Findings
- **Coordinate-wise recurrent gating drives the largest gain**: Over the same fixed compiler, the learned gate beats the strongest fixed rule (LoRA factor averaging) by 31.31 pp, with a much larger margin on multi-domain histories (+41.16 pp) than single-domain ones (+21.45 pp). A task-trained scalar gate sharing one retention coefficient reaches only 53.39% on Clean SD/MD vs. 84.97% for coordinate-wise gating, and attaching RPMem's gate to the external SHINE compiler boosts SHINE's 7-variant PERMA average from 29.26% to 85.01%.
- **Cross-backbone transfer works across dense and MoE families and accelerates target learning**: Reusing the frozen Qwen3-8B session encoder and adapting only the target decoder across Qwen3-4B, Ministral-3-8B, Qwen3.5-9B, and Qwen3.5-35B-A3B improves all 28 backbone–setting pairs over training from scratch, raising the cross-model average from 75.97% to 89.64%. Mid-history backbone swaps preserving the accumulated state and source gate reach 85.37% (4B→8B) and 76.02% (8B→4B) on PERMA Noisy SD.
- **Strong long-horizon resilience and zero-shot gate transfer, with clear boundaries on verbatim factual QA**: On PrefEval, LightMem drops from 81.30% at 10 turns to 73.52% at 300 turns, whereas RPMem climbs from 69.81% to 74.81% to take first place. Zero-shot PERMA-trained gates transfer to PersonaMem-v2 (Qwen3-8B) at 36.25%, still beating Full Context (31.10%) and LightMem (30.46%). However, on evidence-grounded factual QA in LoCoMo (Gold), RPMem (16.99%) and Metis-9B (16.81%) both trail RAG (21.97%) and Full Context (63.00%).

## Highlights & Insights
- **Formalizing and realizing lifecycle independence**: Prior parametric memory systems tie memory tensors to a single backbone's hidden space, discarding user memory upon model upgrades. RPMem's three-way split—frozen encoder, shared latent state, replaceable decoder—decouples long-term agent memory from backbone churn for the first time.
- **Emergent structured memory management from a 0.5M-parameter gate**: Despite receiving no query input, the coordinate-wise gate trained solely on answer cross-entropy learns to write domain-establishing events more strongly than supplements and to selectively revise same-domain coordinates while protecting cross-domain information.
- **Reusable "general compilation + task-specific consolidation" paradigm**: Separating general session internalization (via offline forward-KL distillation) from lightweight scenario-specific consolidation generalizes naturally to long-horizon coding repositories, multi-turn tool state tracking, or portable user personalization across model fleets.

## Limitations & Future Work
- **Scenario specificity of the consolidation gate**: Because Stage 2 optimizes the gate for a target application's retention pattern, zero-shot transfer across divergent memory regimes still leaves a gap (38.14% zero-shot from PERMA vs. 45.73% target-trained on PersonaMem-v2 with Qwen3.5-9B), motivating future cross-scenario consolidation training.
- **Lossy compression for verbatim factual recall**: As the LoCoMo (Gold) comparison shows, compressing histories into a fixed-size parametric state can blur closely related facts and lose exact source attribution, suggesting hybrid designs that pair RPMem with explicit textual retrieval for citation-heavy queries.
- **Upfront compilation and per-backbone decoder adaptation cost**: Training the shared source compiler takes ~338 GPU-hours and onboarding each new backbone requires a one-pass decoder adaptation (~247 GPU-hours for Qwen3.5-9B); while amortized quickly at large user scale, it remains a non-trivial upfront investment for small deployments or very frequent model swaps.

## Related Work & Insights
- **vs Metis / MEMORYLLM / M+**: Architecture-native parametric memory models also support forward-only updates and cross-session evolution, but hard-wire memory dimensions and projections to one backbone; RPMem moves memory and gating into a model-independent latent space, outperforming Metis-9B by 14.35 pp on a matched Qwen3.5-9B backbone while enabling cross-backbone reuse.
- **vs Doc-to-LoRA / SHINE**: Prior context-to-LoRA hypernetworks also map text to LoRA in a single pass via Perceiver resamplers, but produce static per-session snapshots without cross-session evolution; RPMem adds coordinate-wise recurrent consolidation and shows that retrofitting the same gate onto SHINE yields a +55.75 pp gain on PERMA.
- **vs Mem0 / LightMem / RAG**: External text memory offers transparent provenance and superior exact factual lookup over short histories, but incurs growing retrieval and prompt-processing overhead on every query; RPMem achieves zero historical query tokens, constant 0.043 s writes, and ~78× faster forward passes on 32K histories.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly formulates and solves lifecycle-independent parametric memory through a simple, well-motivated two-stage decoupling of compilation, recurrent gating, and backbone decoding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 3 benchmarks, 5 diverse backbones (including MoE), matched-backbone controls, mid-history swaps, streaming cost profiling, memory-dynamics analysis, and candid factual-QA limitations on LoCoMo.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, complete algorithms and equations, clear figures, and disciplined empirical claims throughout.
- Value: ⭐⭐⭐⭐⭐ Removes two major blockers—cross-session evolution and backbone lock-in—that have kept parametric agent memory from practical long-term deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MultiSessionCollab: Learning User Preferences with Memory to Improve Long-Term Collaboration](../../EMNLP2026/llm_agent/multisessioncollab_learning_user_preferences_with_memory_to_improve_long_term_co.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)
- [\[ICLR 2027\] Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents](memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents.md)
- [\[ICLR 2026\] Seeing, Listening, Remembering, and Reasoning: A Multimodal Agent with Long-Term Memory](../../ICLR2026/llm_agent/seeing_listening_remembering_and_reasoning_a_multimodal_agent_with_long-term_mem.md)
- [\[ICLR 2027\] From Uncertainty to Action: Learning to Steer LLM Agents](from_uncertainty_to_action_learning_to_steer_llm_agents.md)

</div>

<!-- RELATED:END -->
