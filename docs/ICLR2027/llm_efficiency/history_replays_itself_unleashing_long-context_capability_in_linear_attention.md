---
title: >-
  [Paper Note] History Replays Itself: Unleashing Long-Context Capability in Linear Attention
description: >-
  [ICLR 2027][LLM Efficiency][Linear Attention] NoteBank decouples archival memory from recurrent computation via native-feature sparse writing, channel voting, and raw-text replay, boosting 1M-token Gated DeltaNet RULER accuracy from 1.7% to 70.3% at <=0.025% added FLOPs.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Linear Attention
  - Long-Context Modeling
  - Episodic Memory
date: 2026-12-19
content_hash: 921fc47fe7d996b9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/) for clean math rendering, diagrams, and cross-venue search.

# History Replays Itself: Unleashing Long-Context Capability in Linear Attention

**Conference**: ICLR 2027  
**arXiv**: [2610.15715](https://arxiv.org/abs/2610.15715)  
**OpenReview**: [https://openreview.net/forum?id=Q9UhSURI9U](https://openreview.net/forum?id=Q9UhSURI9U)  
**Area**: LLM Efficiency  
**Keywords**: linear attention, long-context modeling, sparse episodic memory, native-feature addressing, evidence replay  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/](https://en.papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/)  

## TL;DR
NoteBank is a training-free, plug-and-play sparse episodic memory that decouples long-term evidence storage from recurrent computation using only the backbone's native features for writing, addressing, and forward replay, lifting 1M-token Gated DeltaNet RULER retrieval accuracy from 1.7% to 70.3% with $\le 0.025\%$ added analytical FLOPs and ~1/2,600 the persistent storage of a matched full-MHA KV cache.

## Background & Motivation
Linear attention and selective state-space models (such as Mamba-2, DeltaNet, and Gated DeltaNet) compress sequence history into a fixed-size recurrent state, delivering linear-time prefill and constant-size attention memory. This efficiency has made recurrent layers a cornerstone of recent large-scale hybrid models including Jamba, MiniMax-01, and Qwen3.5. Yet on long-range retrieval and associative recall, recurrent models still lag sharply behind full softmax attention, collapsing toward near-zero accuracy at extreme context lengths and cementing the belief that finite state capacity sets a hard ceiling on their long-context capability.

The underlying tension comes from overloading a single fixed-size recurrent state with two conflicting jobs: ongoing computation and long-term memory. Ongoing computation continuously transforms and compresses incoming tokens, whereas long-term memory demands that specific historical facts survive intact until an unknown future query makes them relevant. Even sophisticated update rules such as gating or the delta rule (e.g., Gated DeltaNet-2, Titans) still force an ever-growing prefix through a bounded state, causing irreversible overwriting and, in models like Mamba-2, severe state magnitude explosion at very long contexts.

This paper challenges the assumption that poor retention inside a recurrent state means a pretrained recurrent backbone cannot reason over distant evidence once that evidence is made accessible. **Core idea: decouple archival memory from recurrent computation via NoteBank—a training-free episodic archive that selects and indexes sparse raw-text spans using the frozen backbone's own native key/query features before any question is seen, retrieves them via cross-channel voting, and reads them through ordinary native forward replay.**

## Method

### Overall Architecture
NoteBank attaches an external sparse text archive alongside a frozen recurrent or hybrid backbone without modifying model weights or architecture. During context ingestion, the backbone updates its recurrent state chunk by chunk as usual while NoteBank scores token distinctiveness from native keys to archive salient raw-text spans and index them with compact native query vectors. When a question arrives, NoteBank branches from a copy of the retained context state to encode the question, matches its compact query features against all stored note addresses via multi-channel voting, and replays the top retrieved text spans in document order through the backbone's native forward pass before processing the question and generating the answer. Project page: [https://nanboli.github.io/notebank-page](https://nanboli.github.io/notebank-page).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Context Chunks"] --> B["Question-Independent Sparse Writing<br/>Key-Distinctiveness Spans + Compact Addresses"]
    B --> C["Retained Recurrent State + Sparse Note Archive"]
    C -->|Question arrives| D["Native-Feature Multi-Channel Addressing<br/>Query Late-Interaction + Channel Voting"]
    D --> E["Native Forward Replay and Optional Read Adaptation<br/>Replay Top-R Raw Spans & Generate Answer"]
```

### Key Designs

**1. Question-Independent Sparse Writing: Online Span Selection and Compact Indexing via Native Key Distinctiveness**

Because future queries are unknown during context processing, NoteBank must decide what to archive on the fly without invoking an external encoder. It processes the context in non-overlapping chunks of $C$ tokens (default $C=512$ for GDN/GDN-2 and $C=256$ for Mamba-2), prepending a 32-token rolling overlap from the previous chunk so boundary-spanning evidence is not split. Within each completed chunk, NoteBank reuses the backbone's native keys, $\ell_2$-normalizes them, computes the normalized chunk mean, and measures per-channel token distinctiveness via cosine distance, averaged across all recurrent layer-head channels $J = |\mathcal{L}\times\mathcal{H}|$:

$$d_t^{\ell,h} = 1 - \left\langle \widehat{\bm{k}}_t^{\ell,h}, \overline{\bm{\mu}}_{\mathcal{C}(t)}^{\ell,h} \right\rangle, \qquad d_t = \frac{1}{|\mathcal{L}\times\mathcal{H}|}\sum_{(\ell,h)\in\mathcal{L}\times\mathcal{H}} d_t^{\ell,h}$$

Tokens whose keys deviate strongly from the local chunk mean naturally highlight rare entities, numbers, and salient facts at virtually zero extra compute. A 48-token sliding window sums $d_t$ to locate the peak region; NoteBank starts from the sentence containing the window's central token and expands outward sentence by sentence (alternating left and right) up to a token budget $B$ (default $B=64$). Up to $W$ non-overlapping notes (default $W=2$) are written per chunk by excluding sentences overlapping the first note before selecting the second. Each note stores its raw token IDs plus one compact address per channel: every channel $(\ell,h)$ independently picks the token position with the highest $d_t^{\ell,h}$ inside the span and compresses its native query vector via fixed random coordinate selection into $d_\rho = 16$ BF16 dimensions (zero trainable parameters). Using key distinctiveness to pick anchor positions while storing query features aligns stored addresses directly with incoming question queries while letting different channels index different cues within the same span.

**2. Native-Feature Multi-Channel Addressing: Cross-Layer Late-Interaction Matching and Voting**

To avoid maintaining an auxiliary dense retriever or lexical index, NoteBank probes the question through the backbone itself. When question $\bm{Q}$ arrives, it runs $\bm{Q}$ on a temporary copy of the retained context state $\mathcal{S}_T$ to extract native query features and applies the exact same fixed coordinate selection to obtain $d_\rho$-dimensional query vectors $\bm{u}_\tau^{\ell,h}$. Each recurrent layer-head channel then scores every archived note using ColBERT-style maximum cosine similarity over question tokens (normalized in FP32) and casts one vote for its top-scoring note:

$$s_i^{\ell,h} = \max_{1\le \tau \le |\bm{Q}|} \left\langle \widehat{\bm{u}}_\tau^{\ell,h}, \widehat{\bm{\rho}}_i^{\ell,h} \right\rangle, \qquad V_i = \sum_{(\ell,h)\in\mathcal{L}\times\mathcal{H}} \mathbf{1}\!\left[i = \operatorname*{arg\,max}_j s_j^{\ell,h}\right]$$

NoteBank retrieves the top-$R$ notes by vote count (breaking ties in favor of earlier-inserted notes), concatenates their raw token IDs in original document order to form the replay sequence $\bm{R}$, and discards the temporary retrieval state. Discrete channel voting prevents high-magnitude channels from dominating retrieval and turns hundreds of heterogeneous recurrent channels (192 in GDN, 288 in GDN-2, 384 in Qwen3.5-9B's GDN blocks) into a robust ensemble router.

**3. Native Forward Replay and Optional Read Adaptation: Reusing Backbone Computation with Decoupled State Reset**

Unlike KV-offloading or state-caching approaches that inject stale cached representations, NoteBank feeds the retrieved raw text back through the backbone's ordinary forward pass. Starting from a fresh copy of $\mathcal{S}_T$, the backbone processes the replay sequence $\bm{R}$ (at most $R \times B$ tokens) and then processes $\bm{Q}$ again to generate the response. Because readout uses standard forward computation, it requires no separate neural reader, preserves hardware-efficient parallel kernels (e.g., FLA), and in hybrid models like Qwen3.5-9B passes replayed evidence through both recurrent and self-attention blocks.

Decoupling memory from recurrent state also unlocks a crucial rescue mechanism for models with unstable long-context dynamics. Unmodified Mamba-2 suffers severe recurrent-state magnitude explosion on very long sequences even before answering. Because archived evidence lives outside the state, NoteBank can rescale or reset the recurrent state ($\bm{S}^{\ell,h} \leftarrow \lambda \bm{S}^{\ell,h}$ with $\lambda=0$, keeping convolution caches and positions) right before replay, letting the model answer cleanly from replayed text. For downstream tasks where replayed spans may contain distractors, an optional lightweight LoRA adapter (`NB-LoRA`) can be enabled strictly during replay and answer generation while remaining disabled during context prefill and retrieval.

### Loss & Training
The default NoteBank interface (`NB-TF`) is completely training-free and operates on frozen pretrained checkpoints. The optional read-adaptation variant (`NB-LoRA`) attaches rank-$r=8$, $\alpha=16$ LoRA adapters to four selected backbone layers (Q/K/V/O projections in GDN; $x$/B/C/O projections in Mamba-2) and trains them with answer-only mean negative log-likelihood (including EOS), treating context states and discrete note selection as constants while backpropagating through replay and QA. Each backbone trains a single general-purpose adapter on 2,400 Natural Questions-derived short-answer examples (1,722 answerable and 678 no-support, totaling <9.3M tokens; 600 AdamW steps, learning rate $5\times 10^{-4}$, batch accumulation 4) and is evaluated zero-shot across all 12 LongBench tasks.

## Key Experimental Results

### Main Results
On six RULER-NIAH retrieval tasks from 4K to 1M tokens across 1.3B recurrent backbones, NoteBank recovers near-constant retrieval accuracy up to 1M tokens with minimal arithmetic and memory cost (H100 80GB, batch size 1, 32 generated tokens):

| Model & Method | RULER @ 1M (%) | Gain vs. Plain | Added FLOPs (%) | GPU Peak (GiB) | CPU Archive (MiB) |
|---|---|---|---|---|---|
| GDN (Plain) | 1.71 | - | 0 | 2.93 | 0 |
| GDN + NB-TF (top-2) | **70.33** | +68.62 | 0.025 | 3.27 | 0.98 |
| GDN-2 + NB-TF (top-2) | ~70 | +66.6 | $\le$0.025 | - | - |
| Mamba-2 + NB-TF (top-2) | - | +37.8 | $\le$0.025 | - | - |
| Transformer 1.3B (Full) | 0.00 | - | - | 55.18 | 0 |
| Transformer 1.3B (SW4K) | 1.17 | - | - | 5.41 | 0 |
| Transformer 1.3B (InfLLM) | 0.00 | - | - | 7.30 | 48,930.00 |

Beyond synthetic retrieval, NoteBank improves real-world long-context benchmarks across 1.3B research models (LongBench-v1, 12-task macro-average) and larger off-the-shelf models (MemoryAgentBench 2,100-question QA subset and LongBench-v2 375-question QA/dialogue subset):

| Benchmark | Backbone | Plain | JRT / Clean start | NB-TF | NB-LoRA |
|---|---|---|---|---|---|
| LongBench-v1 (Overall) | GDN (1.3B, 2K pretrain) | 15.49 | 15.67 (JRT) | 16.07 (top-1) | **23.03** |
| LongBench-v1 (Overall) | Mamba-2 (1.3B, 4K pretrain) | 6.79 | 5.12 (JRT) | 13.43 (top-4) | **17.10** |
| LongBench-v1 (Overall) | Transformer† / Titans+SSC† (16K pretrain) | 16.05 / 16.50 | - | - | - |
| MemoryAgentBench | Mamba-2-8B | 0.0 | 13.0 (Clean start) | **14.7** (top-4) | - |
| MemoryAgentBench | Qwen3.5-9B (YaRN) | 55.7 | - | **56.8** (top-4) | - |
| LongBench-v2 (QA/Dialogue) | Qwen3.5-9B (YaRN) | 46.1 | - | **49.3** (top-8) | - |

### Ablation Study
Holding the archive and top-1 replay budget fixed, the authors compare alternative routing signals (Tables 3 & 8; LongBench uses a fixed LoRA reader) and run a $2\times 2$ controlled study on GDN to separate memory access from read adaptation (Table 4):

| Routing Signal | Auxiliary Retriever | Time @ 1M (ms) | RULER @ 1M (GDN / Mamba-2) | LongBench (GDN / Mamba-2) |
|---|---|---|---|---|
| Random | None | - | 1.7 / 0.0 | 21.96 / 13.83 |
| Input embedding | None | 7,600 | 30.8 / 20.8 | 22.40 / 16.70 |
| Native (NB default) | None | **26** | 59.8 / 37.6 | 23.03 / 14.25 |
| BM25 | Lexical index | 87 (CPU) | **64.0** / **52.7** | 23.50 / **18.66** |
| BGE | External encoder | 2,630 (full-bank) | 45.4 / 34.0 | **23.77** / 17.24 |

| GDN Setting (top-1) | RULER @ 1M (Frozen) | RULER @ 1M (LoRA) | LongBench (Frozen) | LongBench (LoRA) |
|---|---|---|---|---|
| w/o NoteBank | 1.7 | 1.7 | 15.49 | 22.72 |
| w/ NoteBank | **59.8** | 58.4 | **16.07** | **23.03** |

### Key Findings
- **Memory access drives 1M retrieval, whereas LoRA drives most of GDN's LongBench gain**: The $2\times 2$ control on GDN shows that LoRA alone leaves 1M RULER at 1.7% while training-free NB-TF jumps to 59.8%. Conversely, on LongBench, LoRA without NoteBank already climbs from 15.49 to 22.72, with NoteBank adding only 0.31 points on top; on summarization, NB-LoRA actually trails NB-TF (11.37 vs. 13.52 on GDN; 7.46 vs. 16.51 on Mamba-2) due to short-answer adaptation bias.
- **GDN routing nears its archival ceiling while Mamba-2 has substantial routing headroom**: Oracle note selection on 1M RULER (top-4) lifts GDN only slightly from 75.0% to 75.7%, whereas Mamba-2 jumps from 40.4% to 61.6%. Swapping in BM25 similarly raises Mamba-2 from 37.6% to 52.7% at 1M tokens, reflecting Mamba-2's fewer addressing channels (48 vs. 192 in GDN).
- **State explosion explains much of Mamba-2's collapse on ultra-long tasks**: On MemoryAgentBench, plain Mamba-2-8B scores 0.0; merely resetting the state before QA (Clean start) restores accuracy to 13.0%, and replaying retrieved notes pushes it further to 14.7% (single-hop FactConsolidation rises from 14.0 to 22.0).
- **Near-free overhead with backbone-dependent optimal budgets**: At 1M tokens on GDN, total persistent context storage is 74.5 MiB (48 MiB recurrent states, 1.125 MiB conv caches, 24.4 MiB GPU addresses/helpers, ~1 MiB CPU text/metadata)—roughly 1/2,638 of a matched 192 GiB BF16 MHA KV cache—while measured latency increases by only 10.6%–13.2% (125.11s to 140.64s at 1M). Ablations confirm $W=2$ consistently beats $W=1$; optimal $(B,R)$ is $(128,4)$ on 1M RULER (76.8% GDN, 41.3% Mamba-2), whereas LongBench NB-LoRA peaks at $(256,2)$ for GDN (24.13) and $(128,4)$ for Mamba-2 (17.81), and overly coarse chunks ($C=2048$) hurt archive coverage.

## Highlights & Insights
- **Self-contained native memory loop**: Reusing the backbone's own key projections for span selection, compacted query projections for multi-channel voting, and native forward replay for readout turns frozen linear-attention models into million-token retrievers without any external retriever, embedding model, or neural reader.
- **Reframing the fixed-state bottleneck**: Demonstrating that a 2K-pretrained 1.3B Gated DeltaNet can reliably exploit evidence from 1M tokens away proves that the bottleneck lies in coupling storage with recurrent state updates rather than in the backbone's intrinsic reasoning capacity.
- **Plug-and-play value for modern hybrids and unstable SSMs**: NoteBank improves even a strong post-trained hybrid (Qwen3.5-9B, +3.2% on LongBench-v2) without retraining, and its decoupled archive enables state resets that rescue Mamba-2 from long-context numerical divergence.
- **Exemplary diagnostic rigor**: Rather than attributing all NB-LoRA gains to memory augmentation, the authors explicitly disentangle memory access from read adaptation via controlled $2\times 2$ ablations and oracle interventions, clarifying where the method truly shines.

## Limitations & Future Work
- **Coverage limits on multi-evidence and global synthesis tasks**: Writing at most two short spans per chunk and replaying a small top-$R$ budget remains challenging for multi-query/multi-value retrieval and global summarization where relevant facts are widely dispersed.
- **Linear scaling of exhaustive routing and archive size**: Although routing takes just 26 ms and GPU addresses occupy 24.4 MiB at 1M tokens, scaling to tens of millions of tokens or lifelong agent histories will require approximate nearest-neighbor indexing or hierarchical memory consolidation.
- **Heuristic writing and backbone-sensitive routing**: Token selection relies solely on local within-chunk key distinctiveness, and native routing lags BM25 on channel-scarce backbones like Mamba-2; lightweight learned write gates or hybrid lexical-native routers are natural next steps.
- **Modest net memory gain on LongBench after adaptation**: Once LoRA is enabled on GDN, NoteBank adds only +0.31 overall on LongBench-v1, suggesting that longer, more retrieval-intensive real-world benchmarks are needed to fully stress-test the archive beyond synthetic NIAH.

## Related Work & Insights
- **vs InfLLM**: Both are training-free long-context extensions, but InfLLM offloads Transformer KV blocks to CPU (47.78 GiB at 1M tokens) and reuses stale neural KV states; NoteBank targets linear attention, stores raw token IDs plus 16-dim native query addresses (74.5 MiB total persistent storage), and re-encodes retrieved text via forward replay, slashing storage by orders of magnitude.
- **vs Memory Caching (Titans+SSC) / MARCH**: Those methods cache multiple recurrent states during 16K-context pretraining and fuse historical state readouts; NoteBank requires zero pretraining, plugs directly into 2K-pretrained checkpoints, and preserves raw text so evidence can be freshly contextualized once the query is known.
- **vs Just Read Twice (JRT)**: JRT repeats the entire prompt twice to overcome causal single-pass recall limits, doubling compute while still hitting the fixed-state bottleneck at long contexts; NoteBank replays only $R\times B$ retrieved tokens, achieving constant-cost readout and strong 1M-token accuracy.
- **vs External RAG (BM25 / BGE)**: External retrievers require separate lexical indexes or embedding encoders (2,630 ms for full-bank BGE encoding), whereas NoteBank reuses features already computed during prefill for 26 ms native routing while keeping the router interface modular enough to swap in BM25 if desired.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Turning native key distinctiveness, compact query channel voting, and raw-text replay into a zero-training episodic memory cleanly breaks the fixed-state ceiling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 1.3B–9B pure recurrent and hybrid backbones from 4K to 1M tokens, with candid $2\times 2$ attribution and oracle diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, honest, and transparent in FLOPs/storage accounting, runtime measurements, and failure-mode analysis.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, near-zero-overhead plug-in for extending pretrained linear-attention and hybrid LLMs to million-token contexts.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)
- [\[ICLR 2027\] LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention](litetopk_exploiting_the_curse_of_dimensionality_for_a_fused_indexer-topk_kernel_.md)
- [\[ACL 2025\] Ref-Long: Benchmarking the Long-Context Referencing Capability of Long-Context Language Models](../../ACL2025/llm_efficiency/ref-long_benchmarking_the_long-context_referencing_capability_of_long-context_la.md)

</div>

<!-- RELATED:END -->
