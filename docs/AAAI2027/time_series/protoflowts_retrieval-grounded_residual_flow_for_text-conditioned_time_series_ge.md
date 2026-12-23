---
title: >-
  [Paper Note] ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation
description: >-
  [AAAI 2027][Time Series][Flow Matching] ProtoFlowTS retrieves a latent starting point and refines it into a new signal, lowering FID and JFTSD against VerbalTS on six benchmarks.
tags:
  - AAAI 2027
  - Time Series
  - Text Conditioning
  - Prototype Retrieval
  - Flow Matching
content_hash: c992b85593c607a8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/protoflowts_retrieval-grounded_residual_flow_for_text-conditioned_time_series_ge/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/protoflowts_retrieval-grounded_residual_flow_for_text-conditioned_time_series_ge/) for clean math rendering, diagrams, and cross-venue search.

# ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.07725](https://arxiv.org/abs/2612.07725)  
**Area**: Time Series  
**Keywords**: time series generation, text conditioning, prototype retrieval, flow matching  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/protoflowts_retrieval-grounded_residual_flow_for_text-conditioned_time_series_ge/](https://en.papernotes.org/AAAI2027/time_series/protoflowts_retrieval-grounded_residual_flow_for_text-conditioned_time_series_ge/)  

## TL;DR

ProtoFlowTS retrieves a latent starting point from its training bank and uses a conditional residual flow to generate a waveform; against VerbalTS, single-trajectory inference lowers FID and JFTSD on all six benchmarks and raises CTTP on five.

## Background & Motivation

“Start with periodic fluctuations, decline, then rebound” specifies a temporal structure without assigning a value at each time step. A generator must preserve these constraints while leaving room for variation in amplitude, phase, and local fluctuations. A direct conditional generator such as VerbalTS can produce new waveforms, but the same mapping must decide both which family of signals to use and how to realize an instance within that family.

Nearest-neighbor retrieval has the opposite bias: it can return a waveform observed in the past, but it can only select from a finite bank and cannot repair details that do not fit the current description. If retrieval places the starting point in a suitable latent neighborhood, the generator need not travel from a generic prior across several distinct temporal patterns.

**Core idea: Construct a latent starting point from similar training examples and let a conditional flow adjust it into a new series consistent with the current description.**

## Method

### Overall Architecture

Offline, ProtoFlowTS trains a temporal tokenizer and then builds a frozen repository from the training pairs. Inference takes only the query text: family-aware prototype retrieval supplies a starting point, residual latent flow generates a new latent, and quantization and decoding produce a univariate or multivariate time series. When multiple generations are affordable, temporal–text reranking selects from completed candidates; the main experiments do not use this branch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Training series"] --> A["Temporal tokenizer"]
    A -->|Continuous latents| B["Family-aware<br/>prototype retrieval"]
    T["Training texts"] -->|Offline indexing| B
    Q["Query text"] --> B
    B -->|Start state| C["Residual latent flow"]
    Q -->|Text conditioning| C
    A -.->|Training only: target latent| C
    C --> D["Quantize and decode"]
    D -->|Single trajectory| O["Generated time series"]
    D -->|Multiple candidates| E["Temporal–text reranking"]
    Q --> E
    E --> O
```

### Key Designs

**1. Temporal tokenizer: Learn to reconstruct waveforms before adding text conditioning**

The temporal VQ-VAE trains on series alone, so the ambiguity of text does not enter the waveform representation at this stage. The encoder produces continuous features; the reconstruction path quantizes them to the nearest codebook vectors before decoding. The repository stores pre-quantization latents, and the flow interpolates and integrates in this continuous space. The generated endpoint is quantized again before decoding.

This setup handles two requirements separately: a continuous space supports weighted averaging and small changes to sample latents, while the discrete codebook preserves the decoder's training input format. The codebook is not the retrieval index, and bank items are not codebook tokens.

**2. Family-aware prototype retrieval: Restrict the search before aggregating local evidence**

Each bank entry uses a normalized text embedding as its key and the corresponding continuous series latent as its value. Spherical k-means groups entries by their text keys. Each family stores a normalized center in text space and the mean of its series latents. A query selects the top $R$ families by cosine similarity to their centers and searches for the top $K$ text keys within those families only. The method weights the selected family means by temperature-scaled routing scores to get $z_{\mathrm{seed}}$. It weights neighboring latents by temperature-scaled text similarities to get $z_{\mathrm{local}}$.

$$
z_{\mathrm{proto}}=(1-\gamma)z_{\mathrm{local}}+\gamma z_{\mathrm{seed}}.
$$

The local term retains cues from specific waveforms, while the family mean reduces the starting point's dependence on any one neighbor. Even when inference uses just one local neighbor, the blended $z_{\mathrm{proto}}$ need not equal any stored latent. Routing and retrieval choose where to start, not which historical record to return.

**3. Residual latent flow: Learn the text-specific correction from the retrieved start**

At training time, the model connects the retrieved prototype and the paired series latent with a straight line and samples a random time $t$ along it. A conditional velocity network reads the interpolated state, time, and text. Flow matching trains it to predict the displacement between the endpoints instead of directly regressing the entire waveform.

$$
z_t=(1-t)z_{\mathrm{proto}}+t z_{\mathrm{target}},\qquad u=z_{\mathrm{target}}-z_{\mathrm{proto}}.
$$

At inference, the model integrates the learned velocity field from the text-selected prototype, then quantizes and decodes the endpoint into a new time series. There is no target waveform to interpolate toward at inference time; the straight path supplies training supervision rather than prescribing the inference trajectory.

The residual energy in Eq. (12) is the expected squared distance between the target and prototype. It consists of the conditional variance that remains after observing retrieval evidence and the squared distance between the prototype and the conditional mean. Appendix A.7 specifies the threshold: the retrieved start incurs no larger squared residual than the best evidence-independent start only if the latter term does not exceed the variance explained by retrieval evidence. This does not guarantee output fidelity.

**4. Temporal–text reranking: Select among completed candidates without rewriting their trajectories**

When multiple candidates are needed, instance prototypes, the weighted neighbor aggregate, and the family seed can serve as distinct starting points with the same generator checkpoint. The Temporal–Text Pair Ranker (TTPR) computes a weighted cosine between frozen text and series embeddings. It applies the same nonnegative weight to a dimension's cross-product and its squared terms on both sides before cosine normalization. This is equivalent to scaling both vectors by the square roots of the weights and then taking the ordinary cosine.

The ranking head trains on paired examples with in-batch contrastive supervision and a hardest-negative margin. Checkpoint selection uses only validation data. The ranker does not use test ground truth or update the generator. Different starting points produce different candidates; reranking only changes which series is returned.

### A Worked Example

Consider “oscillate briefly, then decline, then form two peaks during the rebound.” This illustrates the mechanism rather than reporting another experiment. By default, the method selects two semantic families, finds one nearest neighbor within them, and blends that neighbor's continuous latent with the family seed, which receives weight 0.25. A neighbor with a decline and rebound but only one peak can still be a useful starting point. The text conditions the velocity network, so the correction is not confined to the neighbor's shape. After integration, quantization, and decoding, the model returns the generated waveform; whether it has two peaks still has to be checked.

### Loss & Training

Training proceeds from unconditional reconstruction to frozen-bank construction to conditional residual flow. Bank construction and flow training use a frozen Long-CLIP retrieval encoder. Direct self-matches are excluded when the paired item can be identified. Retrieval embeddings need not be the same as the text features supplied to the flow: the latter can use text backbone features, alignment features, or both to preserve phrase-level details and global semantics.

Flow matching uses squared error between the predicted velocity and $u$. Auxiliary terms are endpoint Smooth L1, decoded reconstruction MSE, prototype-to-target Smooth L1, and a bidirectional in-batch alignment loss from a frozen teacher, weighted 0.5, 1.0, 0.1, and 0.1, respectively. The endpoint estimate in Appendix A.1 extrapolates the current velocity over the remaining time rather than performing inference-time integration. As written, if both the prototype and target are frozen, the prototype-to-target term supplies no direct gradient to the velocity network.

Appendix A.1 specifies 64 families, the top 2 families, 8 neighbors in training, and 1 neighbor in plain inference. Both temperatures are 0.15, and the blend weight is 0.25. Synth-M, Synth-U, ETTm1, and Traffic use 25 Euler steps and a classifier-free guidance scale of 2.5. BlindWays and Weather use 50 steps with guidance scales of 3.0 and 5.0, respectively.

## Key Experimental Results

### Main Results

The table gives selected means over three runs from Tables 1–2, in FID / JFTSD / CTTP order. FID measures distributional discrepancy in series embeddings. JFTSD measures discrepancy in joint text–series embeddings. Lower is better for both. CTTP measures text–series alignment, with higher scores preferred. VerbalTS results are taken from the baseline's published report, not rerun by the ProtoFlowTS authors.

| Dataset | VerbalTS | ProtoFlowTS (single trajectory) |
|---|---:|---:|
| Synth-M | 29.05 / 32.91 / 64.13 | 4.91 / 15.22 / 61.13 |
| BlindWays | 27.63 / 34.40 / 9.18 | 7.12 / 8.35 / 10.07 |
| Weather | 6.13 / 8.56 / 30.62 | 6.06 / 8.03 / 30.78 |
| Synth-U | 28.29 / 32.26 / 37.56 | 5.38 / 7.72 / 41.90 |
| ETTm1 | 24.19 / 27.10 / 11.10 | 8.09 / 9.03 / 14.22 |
| Traffic | 37.03 / 39.03 / 8.43 | 11.29 / 17.98 / 8.96 |

### Ablation Study

Table 4 reports component removals and inference-time reranking separately on Synth-M. Reranking uses the same trained generator as plain inference but a different candidate budget.

| Config | FID ↓ | JFTSD ↓ | CTTP ↑ |
|---|---:|---:|---:|
| Full model (single trajectory) | 4.91 | 15.22 | 61.13 |
| With TTPR reranking | 6.68 | 15.88 | 64.58 |
| Prototype only, without residual flow | 41.90 | 39.67 | 43.27 |
| Without prototype retrieval | 30.75 | 37.96 | 53.51 |
| Without routing | 17.39 | 19.96 | 52.17 |
| Without family seed blend | 5.22 | 15.69 | 60.84 |

### Key Findings

- On Synth-M, removing residual flow raises FID from 4.91 to 41.90 and lowers CTTP from 61.13 to 43.27. Removing the family seed blend has a smaller effect. Reranking raises CTTP, but also raises FID and JFTSD; this is not a cost-free improvement across all metrics.
- In Table 3, strict zero-shot CTTP from Synth-M to Synth-U is 13.31, versus 37.73 after adaptation with 512 target training pairs. Strict zero-shot keeps the model and bank fixed, adapting length and channels only when necessary. Few-shot adaptation both rebuilds the bank and updates the model, so the difference cannot be attributed to the bank alone.
- In the Synth-M anti-copy analysis in Table 4, nearest-training-sample MSE is 0.000 for the retrieved series, 0.489 for the decoded prototype, and 0.544 for the full output. Appendix Table 8 instead uses nearest-target latent distance to quantify proximity to the held-out support; it is not a paired reconstruction error. Neither diagnostic proves the absence of memorization.

## Highlights & Insights

- Using text both to choose the starting point and to adjust the trajectory makes two failure modes easier to separate. One can first check whether the query went to the wrong semantic family, then check whether the flow made the right waveform changes.
- The transfer bound in Appendix A.4 separates target residual variance, source fitting error, evidence distribution shift, and shift in the optimal residual rule. It explains why relocating the starting point can help, but also why rebuilding a target bank does not guarantee that the source velocity field remains suitable.
- This approach may transfer to signal synthesis tasks with clear conditions but multiple valid realizations, such as generating sensor traces for a given operating state. Test whether semantic neighbors are useful waveform starts before adopting the same family blend.

## Limitations & Future Work

- The authors study offline benchmarks with a fixed training bank. They do not test how to update the bank as the data evolve or whether the output can satisfy application-specific hard constraints.
- The Synth-M anti-copy check measures only nearest-neighbor distance. Appendix Eq. (15) also does not specify another gradient path through which retrieval loss would affect frozen prototypes. Clearer documentation of gradient paths and self-match exclusion, plus cross-domain and per-trajectory analyses, would help assess copying and generalization.
- Improvements on Weather are small in the main table, and CTTP's ability to separate matched and mismatched pairs varies by dataset. Independent checks of trends, event location, and frequency bands could verify semantic compliance, and reranking could be compared under equal generation budgets.

## Related Work & Insights

- **vs VerbalTS**: Both generate time series from text. VerbalTS uses direct conditional generation, whereas ProtoFlowTS explicitly locates its starting point in a training bank. Synth-M shows that this change can improve distributional fidelity without necessarily improving single-trajectory alignment.
- **vs TEdit**: TEdit takes an existing series for attribute-based editing; ProtoFlowTS needs no source series alongside the query. Its analogue of an editing source comes from retrieval and aggregation, so its quality depends on how well the bank covers the query semantics.

## Rating

- Novelty: 4/5. The training bank sets the flow's starting point rather than merely adding another text condition.
- Experimental Thoroughness: 4/5. Six benchmarks, ablations, and transfer tests are covered, but the anti-copy check has limited scope.
- Writing Quality: 4/5. The data flow and residual decomposition are clear; how some losses interact with frozen components needs clarification.
- Value: 4/5. The paper offers a testable alternative for text-conditioned synthesis when the training bank has good coverage.
