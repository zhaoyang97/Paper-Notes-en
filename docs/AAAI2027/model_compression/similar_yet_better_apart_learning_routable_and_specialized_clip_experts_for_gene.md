---
title: >-
  [Paper Note] Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning
description: >-
  [AAAI 2027][Model Compression][Continual Learning] MOSAIC assigns persistent CLIP experts using class affinity and competition, and leads the compared methods on accuracy in two Si-Blurry benchmarks.
tags:
  - AAAI 2027
  - Model Compression
  - Continual Learning
  - CLIP
  - Expert Routing
date: 2026-12-10
content_hash: 8294bcdf30b91c22
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/similar_yet_better_apart_learning_routable_and_specialized_clip_experts_for_gene/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/similar_yet_better_apart_learning_routable_and_specialized_clip_experts_for_gene/) for clean math rendering, diagrams, and cross-venue search.

# Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.05488](https://arxiv.org/abs/2612.05488)  
**Code**: [https://github.com/qicheng04ruoguchai/MOSAIC-CLIP](https://github.com/qicheng04ruoguchai/MOSAIC-CLIP)  
**Area**: Model Compression  
**Keywords**: continual learning, CLIP, expert routing, low-rank adaptation  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/similar_yet_better_apart_learning_routable_and_specialized_clip_experts_for_gene/](https://en.papernotes.org/AAAI2027/model_compression/similar_yet_better_apart_learning_routable_and_specialized_clip_experts_for_gene/)  

## TL;DR

MOSAIC gives each class a persistent CLIP expert in a single-pass image stream, uses class affinity and confusion to determine ownership, and routes through a class posterior, achieving the highest mean final accuracy and accuracy AUC among the methods compared on two Si-Blurry benchmarks.

## Background & Motivation

Continual learning requires a model not only to remember old classes but also to know which learned parameters to use. Modular methods such as DualPrompt can restrict updates to a subset of parameters, but in general continual learning (GCL), classes can vanish and recur across blurry sessions. Arrival time does not determine where knowledge belongs. Session-based allocation can send positives from the same class to different parameters, and no task ID tells the model which ones to use at test time. In CLIP, changes to either encoder can also alter the relative scores of an image against text prototypes for all exposed classes.

Grouping by similarity seems more natural, but it conflates two problems. In the diagnostic in Figure 2, similarity grouping retrieves the correct expert more often than random grouping, yet yields worse classification when the true label is used to specify the expert. Similar classes can share routing evidence while also being strong negatives for one another. Correctly retrieving a set of parameters does not mean that those parameters discriminate well among its classes. Conversely, experts formed by random grouping can classify well under correct assignment without being easy to identify from the input.

**Core idea**: Give each class one persistent expert, preserve affinities useful for retrieval while separating classes that CLIP tends to confuse, and use the same ownership map to retrieve experts at inference time.

## Method

### Overall Architecture

Training takes a labeled image stream with a planned class-exposure schedule. Persistent Class Allocation determines ownership from frozen CLIP statistics, while Paired Class-Owner Experts share a warm update before freezing a common basis and updating by owner. Class-Mediated Routing is refitted at each session boundary. At test time, a single image yields a routing class that looks up one expert, which then predicts the final label over all exposed classes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["Train: labeled image stream"] --> A["Persistent Class Allocation"]
    S --> B["Paired Class-Owner Experts"]
    A -->|Train: ownership constraint| B
    A -->|Train: owner supervision; infer: lookup| C["Class-Mediated Routing"]
    S -.->|Train: cumulative frozen features| C
    X["Infer: image"] --> C
    B -->|Expert checkpoint| P["Selected expert scores exposed classes"]
    C -->|Infer: select one expert| P
    P --> Y["Final class"]
```

### Key Designs

**1. Persistent Class Allocation: attract by affinity, repel by confusion**

Each exposed class maintains three summaries: a regularized diagonal Gaussian of frozen visual features, an average frozen-CLIP response profile over images from that class, and a frozen text prototype. Affinity combines the Bhattacharyya overlap of the Gaussians and shifted cosine similarities of the response profiles and text prototypes, with weights $0.4/0.4/0.2$. Competition instead measures bidirectional confusion in frozen CLIP: it averages the mean probability that images of class A receive for class B and the reverse. The softmax only covers classes exposed at the time, and coordinates for unexposed classes are filled with zeros before the running mean is updated. Allocation evidence therefore does not come from future samples.

A new class typically commits after its 5th eligible observation, and any remaining exposed classes commit at session end. The first $M$ committed classes seed distinct experts. For each later class, affinity and competition are separately percentile-ranked across previously committed classes, then averaged over the classes owned by each candidate expert. The highest-scoring non-full expert is selected:

$$
\Phi(c,e)=\alpha\overline R_a(c,e)-(1-\alpha)\overline R_\chi(c,e)-\eta_{\mathrm{load}}\frac{|C_e|}{K}.
$$

Here $C_e$ is the expert's current class set, $K$ is its capacity, and formal experiments use $\alpha=0.25$. Ranking makes the two statistics comparable, the minus sign discourages grouping strongly confusable classes, and the load term discounts fuller experts. Once a class commits, it keeps its owner: recurring examples update that expert rather than the expert of the current session.

**2. Paired Class-Owner Experts: limit interference with an early-frozen basis**

MOSAIC freezes the CLIP backbone and inserts low-rank adaptation (LoRA) into the key and value projections of both the vision and text Transformers. The warm phase trains one shared vision–text LoRA pair. When the maturity threshold is reached, a thin singular value decomposition of each warm factor $A$ yields a shared basis $A_{\mathrm{sh}}$ from the right singular vectors. The warm update is absorbed into each expert's initial local factor. An expert projection then uses $W_0+B_eA_{\mathrm{sh}}$, with $W_0$ and $A_{\mathrm{sh}}$ frozen and only the owner's $B_e$ updated. The FP32 check in supplementary §S2.1 reports complete agreement between predictions before and after conversion on both datasets; freezing does not replace the learned transform with a random projection.

After freezing, only eligible observations of committed classes can be positive anchors for their owners. Each expert still uses the symmetric CLIP pair loss: image-to-text and text-to-image cross-entropy use only that expert's anchor rows, with diagonal pair targets and all eligible batch pairs in the denominator. The active owner's image anchors and corresponding text embeddings carry gradients; the remaining embeddings are detached, and eligible pending samples can still enter the comparison pool. Confusable classes can therefore remain comparison examples without sharing the positive-anchor updates to their local factors.

**3. Class-Mediated Routing: separate the retrieval class from the final label**

The Router concatenates the frozen visual state (F), a spectrum of similarities to visual prototypes derived from cumulative FIT (V), and a spectrum of similarities to frozen text prototypes (S). These signals describe the image itself, its relation to known visual class centers, and class evidence from CLIP's image–text matching. At each boundary, a newly initialized Router learns a shared representation, class head, and owner head from cumulative FIT frozen features. Cumulative VAL owner cross-entropy selects its checkpoint. The loss is owner cross-entropy plus $4$ times class cross-entropy over exposed labels. The owner head supervises training only; it does not select the expert at inference time.

At inference, the Router selects the highest-probability exposed class, looks up one expert in the fixed ownership map, and has that expert score all exposed classes with its adapted vision and text encoders. A class error at the routing stage need not select the wrong parameters if the two classes share an owner. Conversely, selecting the prescribed expert does not guarantee a correct final prediction. The deployed rule neither sums class probabilities by expert nor restricts final candidates to classes assigned to the selected expert.

### A Worked Example

In Figure 5(b), the Italian greyhound and whippet have affinity 0.559 and competition 0.261. Similarity-only grouping puts them together; MOSAIC separates them. If a whippet image is identified as an Italian greyhound for routing, it will call the latter's expert, but whippet remains a final candidate and the prediction can still be corrected. This hypothetical branch illustrates the mechanism; it is not a recorded prediction from the paper.

### Loss & Training

Formal runs share a frozen CLIP ViT-B/16 and AdamW. CIFAR-100 and ImageNet-R use LoRA ranks 16 and 8, respectively, and each bank has 20 experts, with capacities of 5 and 10 classes per expert. The basis freezes once 30 or 60 classes, respectively, each reach 8 eligible observations. If the threshold is crossed within a batch, eligible samples through the trigger provide warm anchors, while later assigned samples in the same batch can provide local updates (§S2.1, Table S1).

Experiments use a planned class-exposure schedule; early arrivals do not contribute premature supervised expert updates. Frozen FIT/VAL features may be stored on first arrival and used for routing only once their labels are exposed. Raw images are not replayed, but refitting reuses cumulative FIT features and selects the Router on cumulative VAL features. The method is not free of sample-level memory.

## Key Experimental Results

### Main Results

Si-Blurry uses 10 sessions with equal numbers of disjoint and blurry classes. Redistribution takes 50% of each session's pooled blurry-class samples. Methods share the same exposed-class test set at each session boundary, with no task or session ID. $A_{\mathrm{last}}$ is final accuracy. $A_{\mathrm{auc}}$ is the normalized trapezoidal area of session-end accuracy against cumulative arrival fraction, without an artificial session 0. Forget averages the drop from best earlier to final accuracy across classes exposed before the final session. BWT averages the final accuracy change relative to each such class's introduction.

Selected rows from Table 1 show percentages as mean ± sample standard deviation over 5 seeds; the comparator is the highest-mean baseline in the table for each dataset and metric.

| Dataset | Metric | MOSAIC | Strongest compared baseline | Gain (percentage points) |
|---|---|---:|---|---:|
| CIFAR-100 | $A_{\mathrm{last}}$ | 79.79 ± 0.42 | MG-CLIP: 77.54 ± 0.36 | +2.25 |
| CIFAR-100 | $A_{\mathrm{auc}}$ | 85.59 ± 0.34 | MG-CLIP: 81.35 ± 0.46 | +4.24 |
| ImageNet-R | $A_{\mathrm{last}}$ | 80.04 ± 0.43 | CLAP4CLIP: 77.01 ± 0.11 | +3.03 |
| ImageNet-R | $A_{\mathrm{auc}}$ | 84.44 ± 0.48 | CLAP4CLIP: 83.11 ± 0.42 | +1.33 |

### Ablation Study

Table 2 varies only $\alpha$, leaving the other components fixed. $R_{\mathrm{auc}}$ aggregates the rate of selecting the true class's owner, $O_{\mathrm{auc}}$ aggregates classification accuracy when the true class specifies the expert, and $E_{\mathrm{auc}}$ aggregates classification accuracy under actual routing. Values are mean percentages over 3 seeds.

| Dataset | Allocation | $R_{\mathrm{auc}}$ | $O_{\mathrm{auc}}$ | $E_{\mathrm{auc}}$ |
|---|---|---:|---:|---:|
| CIFAR-100 | Competition only | 87.09 | 92.78 | 85.70 |
| CIFAR-100 | Joint | 87.13 | 92.72 | 85.75 |
| CIFAR-100 | Affinity only | 89.91 | 88.40 | 83.52 |
| ImageNet-R | Competition only | 86.27 | 86.48 | 84.26 |
| ImageNet-R | Joint | 86.46 | 86.94 | 84.65 |
| ImageNet-R | Affinity only | 88.80 | 86.35 | 83.98 |

The ImageNet-R excerpt from Table 3 includes final accuracy only: its other accuracy column mixes the full model's stream-progress AUC with unweighted session means for the variants, which are not directly comparable as the same metric (§S1.3). The ImageNet-R sweep in Figure 4 also labels AUC differently from Table 2, for example 84.74 rather than 84.65 for the joint configuration. The two summaries are retained as reported, not treated as identical.

| Config | $A_{\mathrm{last}}$ (%, 3 seeds) | Note |
|---|---:|---|
| Full model | 80.267 ± 0.337 | Paired adaptation with a fixed shared basis |
| No early-frozen basis | 77.628 ± 0.526 | Removes the basis mechanism |
| Unfrozen shared basis | 64.550 ± 0.335 | Continues updating the shared basis |
| Direct expert-index prediction | 79.067 ± 0.433 | Does not look up the routing class |

### Key Findings

- On both datasets in Table 2, affinity-only allocation retrieves the correct owner more reliably than competition-only allocation but reduces both oracle and real-routed classification AUC. Joint allocation has the highest mean real-routed AUC, but its matched-seed gain over competition only is +0.053 ± 0.295 percentage points on CIFAR-100 and +0.386 ± 0.097 on ImageNet-R (§S3.2). The former should not be read as a consistent gain.
- The highest final accuracy does not imply the least forgetting. In Table 1, CIFAR-100 Forget is 8.82 for MOSAIC and 7.12 for DualPrompt; ImageNet-R BWT is −5.86 for MOSAIC and −2.38 for FlyPrompt. Retention and absolute accuracy should be read together.
- In supplementary §S3.2, using the Router class head directly gives 82.65% final accuracy and 86.97% AUC on the same 3 CIFAR-100 seeds, above 80.03% and 85.75% for hard-routed MOSAIC. In a separate zero-shot experiment, an offline ensemble of 20 experts reaches 74.17% on ImageNet-R and 46.86% on ImageNet-Sketch, against 72.10% and 45.30% for frozen CLIP. These are not single-expert online inference results.

## Highlights & Insights

- Treating similarity and confusion as distinct observations makes it possible to tell evidence for co-location from evidence that a related class is a hard case better assigned elsewhere. Routing accuracy alone favors recognizable groups even when their classes are hard to distinguish.
- Retrieval and classification use the same ownership map but different prediction rules. Following the analysis in §S3.4, future evaluations can separately count errors introduced by selecting the wrong owner and corrections made by non-owner experts instead of collapsing both into routing failure.

## Limitations & Future Work

- Training uses advance knowledge of class identities and the exposure schedule, and retrains the Router at session boundaries. Inference without a task ID does not imply boundary-free training or open-world class discovery.
- Fixed ownership cannot correct early assignments based on later distributions; expert capacity is finite, and the per-sample feature cache grows with the stream. Table S6 reports roughly 236 MB and 143 MB of cache, respectively. Using a single expert does not remove the cost of scoring each exposed class.
- Direct use of the class head was already stronger in one diagnostic. A follow-up could test on a separate validation set when to trust the head and when to call the expert at the same memory and compute budget, and report seen-class and transfer outcomes separately.

## Related Work & Insights

- **vs Online-LoRA**: Online-LoRA detects distribution shifts from loss dynamics and regularizes online low-rank updates. MOSAIC instead decides which set of low-rank parameters each class will update, explicitly handling class recurrence in blurry sessions.
- **vs MoE-Adapters**: Both use adapters to isolate some knowledge. MOSAIC replaces structured task ownership with a reusable class-to-owner map and measures expert retrieval separately from specialist competence.

## Rating

- Novelty: 4/5. It distinguishes affinity-based grouping from separation of strong competitors and uses ownership for both learning and retrieval.
- Experimental Thoroughness: 4/5. Multi-seed comparisons and paired diagnostics are informative, but the main comparison covers only two image benchmarks.
- Writing Quality: 4/5. Components and diagnostics align clearly, though Table 3 mixes aggregation rules.
- Value: 4/5. The work provides reusable allocation and evaluation ideas for continual adaptation without task IDs.
