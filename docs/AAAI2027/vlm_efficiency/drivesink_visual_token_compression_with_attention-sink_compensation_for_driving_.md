---
title: >-
  [Paper Note] DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs
description: >-
  DriveSink shortens driving video token sequences through diversity selection and uses the BOS attention sink to carry low-score scene context.
tags:
  - AAAI 2027
  - VLM Efficiency
  - Visual token compression
  - Attention sink
  - Multi-view video
content_hash: 2d65fc69df5af54e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_efficiency/drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_efficiency/drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_/) for clean math rendering, diagrams, and cross-venue search.

# DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs

**Conference**: AAAI 2027 (acceptance is author-reported only)  
**arXiv**: [2612.05634](https://arxiv.org/abs/2612.05634)  
**Code**: [https://github.com/msls38/DriveSink](https://github.com/msls38/DriveSink)  
**Area**: Multimodal Efficiency  
**Keywords**: visual token compression, attention sink, multi-view video, inference acceleration  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_efficiency/drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_/](https://en.papernotes.org/AAAI2027/vlm_efficiency/drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_/)  

## TL;DR

DriveSink shortens the visual sequence of a driving multimodal large language model through diversity selection and writes low-score context into the beginning-of-sequence (BOS) token; at 10% nominal retention it preserves 99.8% of the uncompressed STSBench score and reaches 3.19 times the uncompressed prefill throughput on NuInstruct.

## Background & Motivation

Multi-camera driving video gives a vision-language model (VLM) several perspectives on the same scene, but higher resolution, more frames, and more cameras all lengthen the visual sequence sent to the language model. Compression aims to spare later decoder layers from repeatedly processing near-duplicate representations of a vehicle or stretch of road. Ranking by attention alone can fill a small budget with similar patches from adjacent frames. Dropping a fixed view is also a poor fit when the evidence available from each camera changes over time.

A token that does not warrant its own slot may still contribute useful context in aggregate. Diversity selection frees slots for distinct pieces of explicit evidence, but it does not give the model access to context among removed tokens. Figure 1 suggests a different route: in the authors' observations, BOS draws roughly 20%–40% of attention across layers despite not explicitly carrying visual semantics. That existing position can host a summary without lengthening the compressed sequence.

**Core idea: separate the selection of explicit visual evidence from compensation for low-score context, using limited visual slots for the former and the frequently attended BOS position for the latter.**

## Method

### Overall Architecture

Given road-driving images or video and a text instruction, the vision encoder and projector produce visual tokens, and the early decoder layers process the full sequence. At the compression layer, shared scoring feeds two parallel operations: attention-sink compensation updates BOS, and diversity compression shortens the explicit visual sequence. The later layers receive the enhanced BOS, retained visual tokens, original nonvisual special tokens, and text instructions. They produce the original benchmark response; the module is not a separate driving controller.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Driving imagery<br/>and instruction"] --> B["Vision encoding<br/>and early decoding"]
    B --> C["Shared scoring"]
    C --> D["Attention-sink<br/>compensation"]
    C --> E["Diversity compression"]
    D -->|Enhanced BOS| F["Later decoding"]
    E -->|Retained visual tokens| F
    B -->|Text and other special tokens| F
    F --> G["Driving benchmark response"]
```

### Key Designs

**1. Shared scoring: estimate frame salience and camera context separately**

A prominent token in one frame may not be representative of the scene seen by that camera. DriveSink first groups tokens by camera and time step. At the compression layer it averages visual queries within each group, then takes dot products between the group query and individual token keys. In models with grouped-query attention (GQA), query heads are first grouped by KV head. For each KV head, softmax is restricted to that view-frame group; the probabilities are averaged across heads and multiplied by the current token's hidden-state Euclidean norm. This yields the utility term without using text instructions to rank visual positions directly.

The event-relevance term uses a broader reference set. The average visual hidden state across frames of the same camera serves as its prototype, and each token is scored by its dot product with that prototype. Multiplying the positive parts of the two scores zeroes out a token with nonpositive prototype similarity, even if its within-group attention is high. Here, “event” denotes feature-based relevance to a view, not detection supervised by event labels. The two branches share this score but pass no candidate sets to each other (Eqs. 1–5).

**2. Attention-sink compensation: write a low-score summary into BOS**

Attention-sink compensation pools the complement of the global top $k$ by score, whereas diversity compression selects its retained tokens separately from the full visual sequence. The two sets are not complements of each other. Here $k=\lceil Nr\rceil$, $N$ is the original visual token count, and $r$ is nominal retention. “Background” means relatively low-scoring, not necessarily part of the physical background. A low-score token selected for diversity can also contribute to the summary. Excluding the top-scoring tokens reduces the likelihood of repeating explicit evidence relative to pooling all tokens, but it does not guarantee disjoint information.

Within the background set spanning all cameras, scores are standardized using the set mean and standard deviation, then passed through a softmax with temperature $\tau$. Lower temperatures emphasize the higher-scoring members of this set; higher temperatures approach uniform averaging. The weighted hidden-state sum $z_{\mathrm{drive}}$ is normalized and added as a residual scaled by the original BOS state norm (Eqs. 6–10):

$$
\tilde h^K_{\mathrm{BOS}} = h^K_{\mathrm{BOS}} + \lambda \lVert h^K_{\mathrm{BOS}}\rVert_2 \frac{z_{\mathrm{drive}}}{\lVert z_{\mathrm{drive}}\rVert_2}.
$$

The original BOS state remains the base, and $\lambda$ controls how much is injected relative to its norm. The summary neither occupies a new slot nor replaces a retained visual token. It supplies later layers with additional context, but cannot recover the spatial detail of the original background sequence.

**3. Diversity compression: retain distinct explicit evidence within each camera view**

Utility alone can favor several similar features from neighboring frames, while visual difference alone can reward an irrelevant outlier. DriveSink calibrates each candidate's cosine distance from a reference token $j$ using the candidate's own score $I_i$ (Eqs. 11–14):

$$
 d(j,i) = \bigl(1-\cos(v_j,v_i)\bigr) I_i.
$$

This distance is asymmetric. To seed the set, the method checks each candidate's distance to its nearest other token and takes the one with the largest such distance. Each subsequent step checks only unselected candidates against their nearest selected token, again choosing the maximum. A candidate with a high score thus cannot claim another slot on score alone if the selected set already contains a very similar representation. This process does not use the compensation branch's background mask.

The main text and supplement describe selection within each camera independently, rounding up the nominal count for each nonempty view. Algorithm 1 states a global budget; supplementary Eqs. 17–18 explain that without a final budget adjustment, the per-view total can exceed the global count by up to $C-1$ tokens, where $C$ is the number of nonempty views. This balances retention across views, not across individual frames. Only the subsequent layers benefit from lower attention, feed-forward network, and KV cache costs.

### A Worked Example

Suppose two cameras each contribute 11 tokens and nominal retention is 20% (illustrative, not measured). Attention-sink compensation excludes the global top 5 and pools the other 17. If the compressor rounds independently without further adjustment, it retains 3 tokens per camera, or 6 in total. A low-score token from a side camera can contribute to the BOS summary and also survive as explicit evidence if it is sufficiently distinct from the already selected tokens.

### Loss & Training

DriveSink is a training-free inference-time intervention, with no added loss function or weight updates. The main experiments prune and compensate at the fourth decoder layer of DriveMM (SigLIP and Llama-3.1-8B), with $\lambda=0.4$ and four NVIDIA H20 GPUs. Text and special tokens do not count toward the pruning budget; BOS keeps its position but its state changes.

## Key Experimental Results

### Main Results

The comparison is against the best-scoring of the four general-purpose compression methods listed for that metric and retention ratio in Table 1, not against an unrestricted state of the art. Scores are as reported. NuInstruct Avg. is $(\mathrm{Accuracy}+\mathrm{mAP}+\mathrm{BLEU}-\mathrm{MAE})/4$; LingoJudge measures the truthfulness of generated responses.

| Dataset | Metric | Retention | Ours | Best general compression baseline | Uncompressed |
|---|---|---:|---:|---|---:|
| DriveLMM-o1 | Overall ↑ | 25% | 42.15 | 38.45 (VisPruner) | 38.63 |
| DriveLMM-o1 | Overall ↑ | 10% | 41.40 | 37.50 (OTPrune) | 38.63 |
| LingoQA | LingoJudge ↑ | 10% | 66.4 | 64.0 (OTPrune) | 70.6 |
| NuInstruct | Avg. ↑ | 15% | 28.54 | 28.56 (PACT) | 30.85 |
| NuInstruct | Avg. ↑ | 10% | 28.20 | 28.07 (DivPrune) | 30.85 |
| STSBench | Avg. ↑ | 10% | 42.43 | 41.19 (VisPruner) | 42.53 |

At 10% nominal retention, DriveSink scores 41.40 on DriveLMM-o1 Overall, exceeding MVPruner's 39.19 in the same-backbone comparison with driving-specific compression methods in Table 2. On STSBench the corresponding scores are 42.43 and 41.30. LingoQA remains 4.2 points below the uncompressed baseline. DriveSink also does not lead NuInstruct at 15%: PACT scores 28.56 in Table 1.

At 10% retention, Table 3 reports prefill and decode throughput ratios of 3.19× and 1.42× on NuInstruct, and 3.17× and 1.02× on STSBench. The FLOP ratio is uncompressed FLOPs divided by method FLOPs, yielding 4.51× and 4.20× respectively. PACT has higher prefill throughput on NuInstruct (5.92×). Baselines use their own pruning layers, and throughput ratios should not be read as end-to-end latency speedups. DriveSink's STSBench score at 10% is identical in both tables (42.43); the speed comparison uses Table 3 only.

### Ablation Study

The following comes from Table 4. At each retention ratio, the only switch is whether attention-sink compensation is enabled. Cells show compressor only → full method.

| Retention | LingoQA | STSBench | NuInstruct |
|---|---:|---:|---:|
| 25% | 68.0 → 68.8 | 43.36 → 42.74 | 29.14 → 29.17 |
| 20% | 67.6 → 67.8 | 43.05 → 43.25 | 29.05 → 28.92 |
| 15% | 66.6 → 68.0 | 42.64 → 42.74 | 28.55 → 28.54 |
| 10% | 65.6 → 66.4 | 41.61 → 42.43 | 27.96 → 28.20 |

### Key Findings

- Attention-sink compensation improves LingoQA at all four ratios but does not help universally: STSBench drops at 25%, and NuInstruct drops at 20% and 15%. The authors suggest branch overlap as one possible explanation but do not quantify that overlap.
- In the scoring ablation on STSBench at 25%, the full configuration scores 42.74; removing norm weighting gives 41.71, using cosine for event relevance gives 42.22, and making both changes gives 41.40 (Table 5). This supports using magnitude in the tested setup, not treating high norms as informative in every backbone.
- The default fusion strength of 0.4 is not optimal for every task (Fig. 4). At 10% in supplementary Table 9, switching to BOS+1 raises NuInstruct from 28.20 to 28.30 but lowers STSBench from 42.43 to 42.22. Table 10 shows that injection alone raises LingoQA from 70.60 to 71.80 without pruning any visual tokens, so not all gains need come from recovering evidence lost to pruning.

## Highlights & Insights

- The useful distinction is between deciding which details deserve explicit slots and deciding where the model can still read coarse context. Using a position that already attracts attention avoids reserving a new summary slot in the compressed sequence.
- Within-frame attention, per-camera prototypes, and global background pooling use different scopes. Carrying this idea to another multi-view video model calls for checking that it has a stable attention sink, rather than assuming any BOS state will carry a useful visual summary.

## Limitations & Future Work

- The evidence is from one backbone and four offline driving benchmarks. It does not establish real-world closed-loop safety or latency, and gains in DriveLMM-o1 Overall do not imply gains on every response field or benchmark.
- Pooling into one vector blends cameras, times, and objects. Rare but important local evidence may neither match its camera prototype nor survive pooling; evaluation by rare scenario, omission rate, and view coverage would complement aggregate scores.
- The pruning layer affects both representation maturity and remaining compute. At 10% in supplementary Table 8, STSBench favors layer 6 while NuInstruct favors layer 10. Comparing quality–throughput curves at matched pruning layers, actual token counts, and fusion strengths would help separate these effects.

## Related Work & Insights

- **vs DivPrune**: Both select explicitly for diversity. DriveSink scales distance by candidate utility and summarizes low-score context separately in BOS. To isolate the summary's contribution, use the same-compressor ablation rather than the gap between the two systems.
- **vs Sinktrack**: Both treat a frequently attended BOS position as a context anchor. DriveSink writes low-score multi-view visual features there to compensate when the visual sequence is shortened.
- **vs Prune2Drive / MVPruner**: These also target inference efficiency for driving imagery. DriveSink distinguishes itself by adding a separate attention-sink compensation branch without lengthening the sequence.

## Rating

- Novelty: 4/5. Defining the pooling and retention sets independently makes this more distinctive than adding a global average to pruning.
- Experimental Thoroughness: 4/5. Four benchmarks and ablations on injection position, pruning layer, and summary construction provide broad coverage, but only one backbone is tested.
- Writing Quality: 4/5. The branch split is clear, though reconciling global and per-view token budgets requires the supplement.
- Value: 4/5. A useful example of measuring throughput gains separately from compensation for a limited visual context.
