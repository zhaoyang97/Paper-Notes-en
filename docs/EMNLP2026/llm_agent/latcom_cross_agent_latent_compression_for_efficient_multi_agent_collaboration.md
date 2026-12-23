---
date: 2026-11-10
description: "LatCom introduces a two-stage cross-agent latent compression framework that maps multi-sender continuous thoughts into fixed-budget slots, achieving 2.46x inference speedup and 70.3% token savings."
tags: ["multi-agent systems", "latent collaboration", "latent compression", "LLM reasoning", "efficiency"]
content_hash: a35b2b6dd8ff8875
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/latcom_cross_agent_latent_compression_for_efficient_multi_agent_collaboration/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/latcom_cross_agent_latent_compression_for_efficient_multi_agent_collaboration/) for clean math rendering, diagrams, and cross-venue search.

# LatCom: Cross-Agent Latent Compression for Efficient Multi-Agent Collaboration

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1068/)  
**Area**: LLM Agent  
**Keywords**: LLM Multi-Agent System, Latent Collaboration, Latent Compression, Cross-Agent Redundancy, Evidence-Structured Training  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/latcom_cross_agent_latent_compression_for_efficient_multi_agent_collaboration/](https://en.papernotes.org/EMNLP2026/llm_agent/latcom_cross_agent_latent_compression_for_efficient_multi_agent_collaboration/)  

## TL;DR
LatCom tackles the receiver-side context explosion and cross-agent representation redundancy in multi-agent latent collaboration by compressing multi-sender continuous thoughts into a fixed number of task-relevant slots via two-stage training, achieving a 2.46× inference speedup and 70.3% fewer output tokens while maintaining competitive task accuracy.

## Background & Motivation
LLM-based multi-agent systems (MAS) have emerged as a powerful paradigm for solving complex reasoning problems, where specialized agents divide labor and aggregate complementary perspectives. Traditionally, multi-agent frameworks coordinate exclusively via natural language messages, requiring agents to project internal cognitive states into discrete token sequences that downstream peers must re-encode from scratch. This repeated text discretization discards nuanced continuous information and imposes significant computational overhead from redundant autoregressive generation and encoding loops. To bypass this communication bottleneck, continuous latent collaboration has gained prominence, enabling agents to exchange internal hidden representations or KV caches directly as continuous thought trajectories.

However, latent collaboration introduces an acute context scalability challenge on the receiver side. When multiple sender agents engage in multi-step continuous reasoning, naively forwarding all uncompressed latent trajectories causes the receiver's context length to grow with both the number of participating agents and the reasoning horizon. This linear expansion substantially increases self-attention computation, inflates memory footprints, and slows down collaborative inference. While initial attempts have explored latent compression, they compress each sender's reasoning trajectory independently before concatenating them at the receiver. Crucially, empirical analysis reveals pervasive cross-agent redundancy: because specialized agents share common task instructions, overlapping factual evidence, and correlated reasoning paths, their combined hidden trajectories exhibit a joint effective rank approximately 43% lower than the sum of their individual ranks, alongside high pairwise cosine and CKA similarities.

Directly concatenating independently compressed trajectories preserves this substantial cross-agent duplication and forces the receiver to filter and untangle overlapping signals during answer generation. Rather than striving for lossless reconstruction of all sender internal states, a practical solution must optimize compressed continuous messages directly for receiver-side task utility under a strict, bounded communication budget. **Core idea: LatCom establishes a cross-agent latent compression framework that aggregates multi-sender aligned trajectories into fixed-size, receiver-readable slots, optimized through a two-stage progressive curriculum—single-sender readability learning followed by multi-sender fusion learning—to eliminate cross-agent redundancy and maximize task utility.**

## Method

### Overall Architecture
The LatCom collaborative inference pipeline consists of four major stages: sender latent generation and space realignment, multi-source sequence aggregation, cross-agent fixed-slot latent compression, and frozen receiver collaborative decoding. Upon receiving a task query, specialized sender agents (e.g., math, science, and code agents) execute multi-step iterative latent rollout without emitting text tokens, mapping their final-layer hidden activations back to the token embedding space. These trajectories are aggregated into a unified sequence alongside prompt embeddings, agent identity tags, and separator markers. A Transformer-based compressor uses learnable slot tokens to extract task-critical information across all senders via bidirectional cross-attention, mapping the sequence into a compact set of $K$ slots (default $K=64$). Finally, these slots are prepended to the frozen receiver's prompt embeddings as a continuous prefix, guiding autoregressive answer generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Input q"] --> B["Sender Latent Rollout & Space Realignment"]
    B --> C["Multi-Source Aggregated Sequence U"]
    C --> D["Fixed-Slot Cross-Agent Compression C_phi"]
    D --> E["Two-Stage Optimization: Readability & Multi-Source Fusion"]
    E --> F["Frozen Receiver Continuous Prefix Decoding"]
```

### Key Designs

**1. Evidence-Structured Training Data Construction: Exposing the Compressor to Heterogeneous Multi-Source Quality**  
To prevent the compressor from overfitting to base QA shortcuts where the receiver solves problems from questions alone, LatCom constructs evidence-level training instances from multi-hop reasoning benchmarks (HotpotQA and MuSiQue-Ans). Single-model-solvable examples and pre-compression-unanswerable instances are systematically filtered out. The associated context passages are segmented into gold supporting facts $G$, fluent but irrelevant non-gold documents $I$, and hybrid mixed documents $R$. Furthermore, an instruction-following model synthesizes an evidence-grounded rationale $r$ conditioned on supporting facts and the ground-truth answer $a$, forming a rationale-augmented target $y = [\text{Reasoning: } r; \text{ Answer: } a]$ that provides rich, dense token-level supervision for receiver decoding.

**2. Unified Multi-Sender Aggregation and Learnable Slot Compression: Eliminating Cross-Agent Latent Redundancy**  
To address the linear context expansion of raw latent relay, LatCom organizes the aligned trajectories of $N$ senders ($Z_i \in \mathbb{R}^{m \times d}$) into a unified input representation $U = [E_C(q), \rho_1, Z_1, \delta, \dots, \rho_N, Z_N] \in \mathbb{R}^{L \times d}$, preserving sender identity and structural boundaries while exposing joint dependencies. The compressor $C_\phi$ shares the Transformer backbone family without the LM head and is initialized with $K$ learnable slot queries $B = [b_1, \dots, b_K] \in \mathbb{R}^{K \times d}$. By performing full cross-attention over the aggregated multi-sender trajectory $U$, the compressor pools complementary signals and collapses redundant dimensions across agents, outputting a compact message $M = C_\phi(U, B) \in \mathbb{R}^{K \times d}$ that bounds the receiver's context regardless of sender count or rollout steps.

**3. Two-Stage Compressor Curriculum: Transitioning from Single-Agent Readability to Multi-Agent Robust Fusion**  
Optimizing a multi-source latent compressor directly from scratch leads to optimization instability and interface misalignment. LatCom introduces a progressive two-stage training paradigm. Stage 1 (single-sender readability learning) operates in a one-to-one setup using only gold evidence trajectories, joint-optimizing receiver task decoding loss $\mathcal{L}_{\text{task}}^{(1)}$, a margin-based contrastive loss $\mathcal{L}_{\text{con}}^{(1)}$ against mismatched in-batch latents, and a full-trajectory alignment loss $\mathcal{L}_{\text{align}}^{(1)}$ combining token-level Jensen-Shannon divergence with a mean representation anchor. Stage 2 (multi-sender fusion learning) transitions to the final many-to-one regime by dynamically sampling 2 to 6 senders from gold, non-gold, and mixed evidence pools, applying multi-source contrastive loss $\mathcal{L}_{\text{ms}}^{(2)}$ to teach the slots how to identify supportive evidence and suppress distracting noise.

### A Worked Example: Multi-Hop Temporal Comparison
Consider resolving the multi-hop query: "Which magazine was started first, Arthur's Magazine or First for Women?":
1. **Evidence Distribution**: Sender 1 (Math/Generalist) is assigned gold document $G_1$ stating Arthur's Magazine was published in 1844; Sender 2 (Science) receives gold document $G_2$ stating First for Women was founded in 1989; Sender 3 (Code) receives distracting non-gold passage $I_1$ about an indie pop band formed in 2009.
2. **Latent Rollout & Aggregation**: Each sender performs 40 latent reasoning steps without emitting text. Their trajectories $Z_1, Z_2, Z_3$ are concatenated with prompt and agent tokens into unified sequence $U$ ($L > 120$).
3. **Cross-Agent Compression**: The 64 learnable slots attend to $U$, filtering out the unrelated 2009 entity while synthesizing the temporal concepts (1844 vs. 1989) into compact representation $M \in \mathbb{R}^{64 \times d}$.
4. **Receiver Generation**: Conditioned on the 64 slots, the frozen receiver generates: "Arthur's Magazine was published from 1844 to 1846. First for Women was started in 1989. Since 1844 is earlier than 1989, Arthur's Magazine was started first. Answer: Arthur's Magazine."

### Loss & Training
Sender and receiver model backbones remain completely frozen throughout optimization; only the compressor parameters $\phi$ are updated.
- **Stage 1 Loss Objective**:
  $$\mathcal{L}^{(1)} = \mathcal{L}_{\text{task}}^{(1)} + \lambda_{\text{con}} \mathcal{L}_{\text{con}}^{(1)} + \lambda_{\text{align}} \mathcal{L}_{\text{align}}^{(1)}$$
  where $\mathcal{L}_{\text{task}}^{(1)} = \mathcal{J}(M_i)$ is receiver cross-entropy loss, $\mathcal{L}_{\text{con}}^{(1)}$ applies a margin contrast ($\Delta=0.57$, temperature $\tau=1.0$):
  $$\mathcal{L}_{\text{con}}^{(1)} = \frac{1}{|N_i|} \sum_{Z^- \in N_i} \text{softplus}\left(\frac{\mathcal{J}(M_i) - \mathcal{J}(M^-) + \Delta}{\tau}\right)$$
  and $\mathcal{L}_{\text{align}}^{(1)}$ aligns output distributions and coarse representations:
  $$\mathcal{L}_{\text{align}}^{(1)} = \frac{1}{|S|} \sum_{t \in S} D_{\text{JS}}(P_t(Z_i), P_t(M_i)) + \alpha \|\bar{M}_i - \bar{Z}_i\|_2^2$$
- **Stage 2 Loss Objective**:
  $$\mathcal{L}^{(2)} = \mathcal{L}_{\text{task}}^{(2)} + \lambda_{\text{ms}} \mathcal{L}_{\text{ms}}^{(2)}$$
  Training uses AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.01) with cosine learning rate scheduling ($2 \times 10^{-5}$ in Stage 1, $1 \times 10^{-5}$ in Stage 2) across global batch size 64.

## Key Experimental Results

### Main Results
Evaluated across 7 public reasoning benchmarks spanning mathematics, science, medicine, and coding under a hierarchical 3-sender (Math, Science, Code) + 1-receiver architecture:

| Benchmark | Metric | TextMAS | LatentMAS | InterLat | LatentMAS-H2O | LatentMAS-hidden | LatCom (Ours) |
|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | | | | | | | |
| GSM8K | Acc. | 89.40 | 88.10 | 85.82 | 83.55 | 86.58 | **89.84** |
| ARC-Easy | Acc. | 96.93 | 95.45 | 95.09 | 94.74 | 95.71 | **97.56** |
| ARC-Challenge | Acc. | 91.66 | 91.72 | 90.78 | 89.85 | 90.44 | **92.81** |
| MedQA | Acc. | 65.49 | 66.33 | 64.16 | 62.00 | **66.67** | 64.67 |
| MBPP-Plus | Acc. | **69.12** | 66.67 | 65.74 | 64.81 | 64.81 | 67.46 |
| HumanEval-Plus | Acc. | 75.87 | **76.22** | 73.47 | 70.73 | 75.00 | 75.61 |
| GPQA-Diamond | Acc. | 41.00 | 46.97 | 45.47 | 43.97 | **47.25** | 45.93 |
| **Average (4B)** | **Acc.** | 75.64 | 75.92 | 74.37 | 72.81 | 75.21 | **76.27** |
| **Qwen3-8B** | | | | | | | |
| GSM8K | Acc. | 91.45 | 92.11 | 91.81 | 91.51 | 92.19 | **92.95** |
| ARC-Easy | Acc. | **98.61** | 96.72 | 96.81 | 96.89 | 96.89 | 97.90 |
| ARC-Challenge | Acc. | 93.65 | 93.26 | 92.15 | 91.04 | 93.86 | **94.76** |
| MedQA | Acc. | 76.87 | 75.45 | 74.53 | 73.62 | 76.11 | **77.40** |
| MBPP-Plus | Acc. | 72.19 | **73.51** | 72.18 | 70.85 | 73.26 | 72.75 |
| HumanEval-Plus | Acc. | 76.85 | 78.06 | 74.64 | 71.22 | 77.17 | **78.44** |
| GPQA-Diamond | Acc. | 44.80 | 47.93 | 46.53 | 45.13 | **47.96** | 46.87 |
| **Average (8B)** | **Acc.** | 79.20 | 79.58 | 78.38 | 77.18 | 79.63 | **80.15** |

### Ablation Study
Ablation of training objectives and fusion strategies on GSM8K:

| Stage & Configuration | Objective Ablation | GSM8K Accuracy (%) | Performance Change |
|---|---|---|---|
| **Stage 1 (Readability Learning)** | Full Stage 1 | 80.06 | — |
| Stage 1 | w/o Contrastive Loss $\mathcal{L}_{\text{con}}$ | 74.53 | ↓5.53 |
| Stage 1 | w/o Alignment Loss $\mathcal{L}_{\text{align}}$ | 68.41 | ↓11.65 |
| **Stage 1 + Stage 2 (Full Pipeline)** | Full training | **89.84** | — |
| Stage 1 + Stage 2 | w/o Multi-Source Contrast $\mathcal{L}_{\text{ms}}$ | 87.47 | ↓2.37 |
| **Fusion Mechanism Control** | Slot Budget | Accuracy (%) | Note |
| Joint Mean Pool | 64 | 78.92 | Parameter-free sequence mean pooling (↓10.92) |
| Single-source Continuation | 64 | 86.47 | Continued training on single-source inputs (↓3.37) |
| LatCom (Joint Multi-Source) | 64 | **89.84** | Cross-agent learned fusion |

### Key Findings
- **Impact of Two-Stage Fusion**: Adding Stage 2 multi-sender fusion improves benchmark accuracy by an average of 9.0 percentage points over Stage 1 alone, with massive boosts on MBPP+ (+16.6 pp) and HumanEval+ (+12.0 pp), confirming that single-sender readability cannot handle multi-source noise and coordination.
- **Criticality of Trajectory Alignment**: Removing $\mathcal{L}_{\text{align}}$ in Stage 1 causes the largest accuracy drop (11.65 pp), showing that anchoring slots to sender predictive distributions prevents the compressor from collapsing into ungrounded pseudo-prompts.
- **Dramatic Efficiency Gains & Lower Entropy**: LatCom achieves a 2.46× average end-to-end inference speedup (up to 3.75× on GSM8K) while cutting generated output tokens by 70.3%. The standalone compression step introduces only 0.116s latency. The receiver exhibits significantly lower predictive entropy throughout generation, indicating cleaner, more decisive context.
- **Slot Capacity & Scalability**: Performance peaks around $K=32 \sim 64$ slots, with $K=128$ yielding diminishing returns. When scaling senders from 3 to 8 under a fixed 64-slot budget, average accuracy drops by only 2.2 percentage points, demonstrating high robustness to multi-agent scaling.

## Highlights & Insights
- **Utility-Oriented Latent Bottleneck**: Rather than forcing the compressor to reconstruct raw sender hidden activations, LatCom optimizes directly for downstream receiver generation utility, avoiding the waste of capacity on task-irrelevant state details.
- **Quantification of Multi-Agent Duplication**: Demonstrates empirically that concatenated multi-agent trajectories suffer from ~43% rank compression redundancy, proving that cross-agent compression is fundamentally necessary for scalable continuous collaboration.
- **Decoupled Two-Stage Training Paradigm**: Disentangles the challenge of establishing a readable cross-model latent interface from the challenge of fusing heterogeneous, noisy evidence across multiple sources.

## Limitations & Future Work
- **Homogeneous Model Family Dependency**: LatCom assumes sender, receiver, and compressor share the same underlying architecture and embedding spaces (e.g., Qwen3 family). Extending latent compression to heterogeneous models with mismatched hidden dimensions and tokenizers remains an open challenge.
- **Rigidity of Fixed Slot Budgets**: In complex code generation tasks where fine-grained syntactic tokens are crucial, a fixed 64-slot bottleneck slightly lags uncompressed latent relay, motivating dynamic or difficulty-adaptive slot allocation mechanisms.

## Related Work & Insights
- **vs LatentMAS**: LatentMAS forwards full KV caches or hidden states, scaling context linearly with agent count and reasoning steps; LatCom bounds communication to a fixed slot budget, eliminating cross-agent redundancy and speeding up inference by 2.46×.
- **vs InterLat**: InterLat independently compresses each sender into individual slot subsets before concatenating them; LatCom performs global cross-agent attention over the aggregated sequence, beating InterLat by 1.90 points on 4B and 1.77 points on 8B.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First to formulate and resolve cross-agent latent redundancy in continuous multi-agent collaboration with a task-utility slot bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 7-benchmark evaluation across 4B/8B backbones, effective rank profiling, t-SNE analysis, decoding entropy checks, and standalone latency audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization, cohesive narrative arc, and transparent presentation of experimental trade-offs.
- Value: ⭐⭐⭐⭐⭐ Highly practical foundation for high-throughput, latency-critical multi-agent continuous reasoning systems.
