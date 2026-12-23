---
title: >-
  [Paper Note] MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning
description: >-
  [AAAI 2027][Graph Learning][Class-Incremental Node Classification] MAEM routes nodes by masked reconstruction and merges experts using topology-aware pseudo-embeddings, ranking second on three of four benchmarks by final Micro with merging enabled.
tags:
  - AAAI 2027
  - Graph Learning
  - Class-Incremental Learning
  - Node Classification
  - Mixture of Experts
content_hash: fe244cf58ac996c0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/graph_learning/maem_mitigating_recency_bias_via_a_replay-free_capacity-controlled_dynamic_mixtu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/graph_learning/maem_mitigating_recency_bias_via_a_replay-free_capacity-controlled_dynamic_mixtu/) for clean math rendering, diagrams, and cross-venue search.

# MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2610.20238](https://arxiv.org/abs/2610.20238)  
**Area**: Graph Learning  
**Keywords**: class-incremental graph learning, node classification, recency bias, mixture of experts, replay-free distillation  
**Web**: [https://en.papernotes.org/AAAI2027/graph_learning/maem_mitigating_recency_bias_via_a_replay-free_capacity-controlled_dynamic_mixtu/](https://en.papernotes.org/AAAI2027/graph_learning/maem_mitigating_recency_bias_via_a_replay-free_capacity-controlled_dynamic_mixtu/)  

## TL;DR

MAEM uses frozen session experts and masked reconstruction routing for class-incremental node classification, merging experts with topology-aware pseudo-embeddings at the expert limit; the merging variant achieves the second-highest final Micro on three of four datasets.

## Background & Motivation

Class-incremental graph learning requires a model to recognize new classes on a growing graph without losing the ability to identify old ones. Only training nodes from new classes provide supervision in each session, but test nodes carry no session ID and must be assigned a label from all classes seen so far. Methods such as LwF use knowledge distillation to constrain a shared model; in Figure 1, LwF's accuracy on early Cora-Full sessions still falls markedly during incremental training. Replay can restore a training signal for old classes, but it requires storing samples or substitutes.

Giving each session its own classifier prevents new gradients from directly overwriting old decision functions, but does not tell the model which classifier to use. Continually fine-tuning a shared router only on new data can shift recency bias into expert selection. Keeping a separate network for every expansion of the label set, meanwhile, grows the expert pool with the number of sessions. **Core Idea**: let frozen experts compete on masked reconstruction error, then constrain synthetic data with graph statistics to distill two experts into one whenever capacity runs out.

## Method

### Overall Architecture

The inputs are the current cumulative graph and labels for the current session's training nodes. Simplified graph convolution (SGC) produces node representations on the cumulative graph with inter-session edges intact, after which a session expert is trained and frozen. At inference, masked reconstruction routing sends each test node to one expert for a global class prediction. If the pool is full before a new expert is added, permutation-aligned merging initializes a replacement and topology-aware distillation frees one slot. Historical nodes can still contribute to propagation on the cumulative graph, but they are neither replayed as supervised examples nor revisited during fusion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    G["Cumulative graph"] --> S["SGC node representations"]
    S -->|Training: current-session supervision| E["Frozen Session Experts"]
    S -->|Inference: test nodes| R["Masked Reconstruction<br/>Routing"]
    E -->|Expert pool| R
    R --> Y["Global node class"]
    E -->|Pool full before insertion: select older experts| A["Permutation-Aligned<br/>Merging"]
    A --> D["Topology-Aware Distillation"]
    D --> P["Replace two older experts"]
```

### Key Designs

**1. Frozen Session Experts: separate propagation from expert updates**

SGC adds self-loops, normalizes by degree symmetrically, and propagates node features for a fixed number of steps without training a shared graph encoder. Optimization in a new session therefore does not change older experts' input space by updating encoder weights. However, adding nodes and edges to the cumulative graph can still change neighborhood aggregates themselves. Each session learns its own classifier, masked autoencoder (MAE), and neighbor predictor from current training nodes, then freezes the entire expert. The classifier covers only the classes assigned to that expert, the MAE supplies a score for comparing experts, and the neighbor predictor supplies a structural signal for later fusion.

**2. Masked Reconstruction Routing: select by input fit, not recent gradients**

Each MAE masks some feature coordinates in SGC representation space, fills them with its learned mask vector, and reconstructs the complete representation. All experts hide the same coordinates for a given test node and compute their respective reconstruction scores $R_e(h)$. MAEM selects the expert with the smallest error and passes the unmasked representation to its classifier. Because different heads cover different classes, the classifier cannot correct a routing mistake if the selected expert does not own the true class. This rule has no shared routing parameters repeatedly updated on recent data, but it does not ensure calibrated errors across experts or equally accurate routing for older classes.

The order invariance in Theorem 1 assumes no inter-session edges in propagation, no fusion, a functionally unique optimum for each session objective, and a unique minimum routing score for a given input. Theorem 2 considers optimal expected mean squared error (MSE): the ideal reconstruction is the conditional mean given the masked observation. A larger gap between the true and competing experts' conditional reconstructions and lower residual variance in that direction tighten the pairwise success bound. The multi-expert bound then subtracts the competitors' failure probabilities via a union bound. This explains why routing improves when the hidden information is predictable and reconstructions are distinct; it is not a direct guarantee for the direction-sensitive loss used in practice.

**3. Permutation-Aligned Merging: align hidden units before averaging compatible weights**

When a new session arrives and the pool is full, MAEM selects the two least activated experts by cumulative routing counts. Averaging the networks directly could mix hidden units that occupy the same position but perform different functions. Git Re-Basin aligns compatible parameters using layer-wise Hungarian matching before averaging them, weighted by the number of training samples represented by each expert. The classifier output rows are mapped into the union of the class sets rather than averaged across unrelated global labels. Theorem 3 shows that if the parameter-to-output map is locally Lipschitz along the fusion segment, the upper bound on the discrepancy between the merged model and the weighted ensemble shrinks with aligned parameter distance. With a Lipschitz Jacobian, the bound can scale with squared distance. This motivates aligned initialization but does not show that averaging alone retains the teachers' knowledge.

**4. Topology-Aware Distillation: retain neighborhood information when consolidating experts**

The neighbor predictor takes the sum and element-wise product of two node representations, so swapping the nodes leaves its input unchanged. It learns edge probabilities from real edges between current training nodes and randomly sampled non-edges. For each real embedding, the model takes the top $k$ predicted neighbors and augments that embedding with their probability-weighted representations. It stores only the mean and variance of these enriched representations as synthesis targets, rather than saving the original nodes or edges for fusion.

At fusion time, both teachers stay frozen and each generates a separate batch by directly optimizing continuous SGC pseudo-embeddings from Gaussian noise. Reconstruction error favors regions that the teacher reconstructs well. Minimizing per-sample prediction entropy encourages confident assignments, while maximizing entropy of the batch-average prediction prevents concentration on a few classes. A frozen neighbor predictor enriches the pseudo-representations so that their mean and variance can be matched to the corresponding teacher's real statistics without generating a discrete adjacency matrix. The fused expert learns temperature-softened labels mapped to the unified class space, retrains its MAE on both pseudo-batches, and distills soft edge probabilities into its neighbor predictor. It then replaces the two teachers before the new expert is added, keeping the active expert count within the limit.

### A Worked Example

Let the limit be 3, with existing experts owning classes 1–2, 3–4, and 5–6. Session 4 brings classes 7–8. If the first two experts have the lowest cumulative activation counts, MAEM aligns, merges, and distills them into one expert for classes 1–4, then adds a new expert for classes 7–8, returning the pool to 3. If a test node is reconstructed best by the fused expert, its classifier selects from classes 1–4 without knowing the node's original session. This illustrates the mechanism rather than reporting an experimental setting or result.

### Loss & Training

The main text presents the theory and routing score in terms of MSE. Appendix F specifies that MAE training, routing, and pseudo-data generation in the experiments all use the same direction-sensitive loss:

$$
\mathcal{L}_{\mathrm{rec}}=\mathcal{L}_{\mathrm{cos}}^{\gamma}+\alpha\mathcal{L}_{\mathrm{Pearson}}+\beta\mathcal{L}_{\mathrm{Norm}}.
$$

The terms are one minus cosine similarity, one minus centered Pearson correlation, and the squared difference of stabilized log norms. This reduces the influence of raw magnitude while still constraining direction, relative coordinate variation, and norm. The defaults are $\gamma=2$, $\alpha=0.6$, and $\beta=0.3$. Appendix D.1 also reports a default mask ratio of 0.1 and 60 pseudo-samples per class for fusion.

## Key Experimental Results

### Main Results

Table 1 uses the class-incremental protocol with inter-session edges preserved. The table below reports final cumulative Micro over five runs (percentages; gains in percentage points). MAEM-N does not merge experts, whereas MAEM-M uses capacity-controlled merging. The strongest external baseline is chosen independently for each dataset by mean Micro.

| Dataset | MAEM-N | MAEM-M | Strongest external baseline | MAEM-N gain |
|---|---:|---:|---|---:|
| ogbn-arxiv | 50.34 ± 1.41 | 48.51 ± 1.85 | PDGNNs 43.48 ± 0.89 | 6.86 |
| Cora-Full | 68.22 ± 0.08 | 67.40 ± 0.28 | DeLoMe 57.96 ± 0.11 | 10.26 |
| Coauthor-CS | 91.99 ± 0.16 | 91.87 ± 0.19 | CaT 90.24 ± 1.56 | 1.75 |
| WikiCS | 75.42 ± 1.64 | 69.19 ± 2.43 | CaT 74.86 ± 0.76 | 0.56 |

Micro is accuracy over the pooled test nodes from all observed sessions; AP gives equal weight to each session's accuracy. AF averages the change from each session's immediate accuracy to its final accuracy, excluding the last session. Negative values closer to zero indicate less forgetting. Routing accuracy is the fraction of test nodes sent to an expert that owns their true class, with ownership defined by the fused class set after a merge. MAEM-N has the highest AP on Cora-Full, Coauthor-CS, and WikiCS but trails PDGNNs on ogbn-arxiv. CaT has an AF closer to zero on WikiCS.

### Ablation Study

The following results correspond to Table 2 and compare fusion configurations for MAEM-M on Cora-Full. All values are percentages.

| Config | Micro | AP | Note |
|---|---:|---:|---|
| Full model | 67.40 ± 0.28 | 63.04 ± 0.25 | Aligned initialization, synthesis, and distillation |
| Random initialization | 61.13 ± 0.30 | 45.87 ± 0.21 | No aligned merge for initialization |
| Without distillation | 60.21 ± 0.39 | 45.20 ± 0.19 | No distillation on pseudo-batches |
| Without topology-aware loss | 60.77 ± 0.30 | 45.71 ± 0.21 | No matching of topology statistics during synthesis |

### Key Findings

- MAEM-M retains the second-highest final Micro on ogbn-arxiv, Cora-Full, and Coauthor-CS, but loses 6.23 percentage points to the no-merge variant on WikiCS. The table alone cannot attribute the larger WikiCS decrease to overlap in session distributions.
- Of the three Cora-Full fusion ablations, removing distillation yields the largest Micro drop, at 7.19 percentage points. Removing the topology-aware loss also takes AP from 63.04% to 45.71%, showing that structural statistics matter in this configuration.
- Raising the Cora-Full expert limit from 9 to 17 increases AP from 60.65% to 65.29%, while routing accuracy stays at about 70–71% (Section 4.3). This suggests that routing to an expert that owns the correct class and distinguishing among classes within that expert are separate problems.
- In the backbone comparison in Appendix D.2, Identity without neighborhood propagation achieves 43.26% Micro on Cora-Full versus 68.22% with default SGC. Graph structure therefore matters beyond the fusion stage.

## Highlights & Insights

- Reconstruction error gives experts a common basis for comparison without comparing classification scores over different class subsets. The trade-off is that each node still passes through every MAE, not just the final classifier.
- Fusion preserves three distinct capabilities: class decisions, reconstruction for routing, and neighborhood relationships. Distilling only the classifier could retain within-expert decision boundaries while leaving the merged MAE poorly suited to routing the right nodes.
- Synthesis takes place in a continuous post-propagation space and uses neighborhood-enriched statistics instead of a copy of the old graph. A similar approach could apply to incremental tasks with a fixed feature space, but the statistics would need to capture the structure relevant to that task.

## Limitations & Future Work

- Fixed linear SGC may be a poor fit for strongly heterophilic graphs or tasks requiring distant relationships; graph expansion can still change old nodes' inputs. Appendix E notes that noisier representations can also degrade pseudo-embeddings and compound errors across repeated merges.
- The cap bounds active expert count, not total classifier-head parameters as the label space grows. Reconstruction routing and synthetic-data distillation incur inference and fusion costs, respectively. Future comparisons could report parameter counts, per-node routing latency, and per-merge cost separately for each capacity.
- Cumulative activation does not directly measure fusion compatibility or the value of rare classes. At the same capacity, future work could compare selection by frequency with selection by distributional similarity and break down results by arrival order and old-class frequency.

## Related Work & Insights

- **vs TAAM**: Both freeze session components. The paper adapts TAAM's prototype routing to individual nodes, whereas MAEM compares node-level masked reconstruction errors. The comparison therefore uses the adapted TAAM, not its original whole-graph routing setup.
- **vs CaT**: CaT saves condensed graph features from each session for later replay; MAEM synthesizes new pseudo-embeddings from frozen experts only at fusion time. The distinction is whether replayable samples are stored persistently, not whether training uses synthetic data at all.
- **vs GraphMAE**: GraphMAE uses a graph encoder for masked graph self-supervision. MAEM reconstructs features after propagation, using the error to select experts and the same feature space to support fusion without the original data.

## Rating

- Novelty: 4/5. Combines independent reconstruction routing with graph-specific, capacity-controlled fusion in one class-incremental protocol.
- Experimental Thoroughness: 4/5. Four graphs, fusion ablations, and a capacity sweep support the findings, but deployment costs need further detail.
- Writing Quality: 4/5. The distinction between the theoretical analysis and practical loss is clear, though implementation details require the appendices.
- Value: 4/5. Useful for studying how to manage a growing pool of graph classifiers without replaying historical supervised examples.
