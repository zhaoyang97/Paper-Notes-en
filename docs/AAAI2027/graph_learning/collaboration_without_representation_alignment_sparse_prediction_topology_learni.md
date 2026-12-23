---
title: >-
  [Paper Note] Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views
description: >-
  [AAAI 2027][Graph Learning][Prediction Consensus] TA-DVFG selects sparse links between heterogeneous graph-view classifiers and improves on full-mesh exchange in controlled benchmarks, though simpler policies can do better for local deployment.
tags:
  - AAAI 2027
  - Graph Learning
  - Vertical Federated Graph Learning
  - Prediction Consensus
  - Sparse Communication Topology
content_hash: 305a5961a4cac772
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/graph_learning/collaboration_without_representation_alignment_sparse_prediction_topology_learni/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/graph_learning/collaboration_without_representation_alignment_sparse_prediction_topology_learni/) for clean math rendering, diagrams, and cross-venue search.

# Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views

**Conference**: AAAI 2027 (acceptance reported in the author manuscript; not independently verified)  
**arXiv**: [2612.11455](https://arxiv.org/abs/2612.11455)  
**Code**: [https://github.com/YinKuanL/TA-DVFG](https://github.com/YinKuanL/TA-DVFG)  
**Area**: Graph Learning  
**Keywords**: vertical federated graph learning, prediction consensus, sparse communication topology, heterogeneous predictors  
**Web**: [https://en.papernotes.org/AAAI2027/graph_learning/collaboration_without_representation_alignment_sparse_prediction_topology_learni/](https://en.papernotes.org/AAAI2027/graph_learning/collaboration_without_representation_alignment_sparse_prediction_topology_learni/)  

## TL;DR

TA-DVFG selects a sparse communication topology for class probabilities using validation data rather than aligning internal representations, reaching 85.54% accuracy on ACM Hard with 5.2 links on average versus a 105-link full mesh, though simpler alternatives can do better for local deployment.

## Background & Motivation

In vertical federated graph learning (VFGL), parties describe the same aligned entities but hold different attributes and relations. A node, for instance, can appear in two graphs built from different relationships. Both views provide classification clues, but their encoders have no reason to share a hidden coordinate system. Approaches such as VFGNN and FedVGCN build collaboration around intermediate representations, shared computation, or jointly optimized fusion. Even when parties can use different encoders, adding an independently trained predictor may require adaptation. The coordinates of class probabilities, by contrast, correspond to the same labels regardless of a model's internal representation.

A common output space answers what can be exchanged, not who should exchange it with whom. A full mesh gives weak or highly redundant predictors many paths to propagate their outputs. Selecting a few contributors can suffice if the deployment consumes just one aggregate decision. If each party also consumes its own updated prediction, it matters whether informative outputs reach the parties that need them. Participant and edge selection therefore cannot be judged by the same static ranking alone.

**Core Idea: Insert a candidate edge into the current communication graph, rerun whole-graph consensus on held-out predictions, and decide whether to retain the edge using the readout the deployment will actually consume.**

## Method

### Overall Architecture

The inputs are aligned classification targets, private graph views, and trained local predictors. The views describe attributes or relationships, not spatial camera viewpoints. The prediction-space interface obtains each party's class distributions; for validation-guided edge selection, the label-holding active party then simulates reliability-aware consensus and readout offline. At inference time, the selected edges and reliabilities are fixed, and consensus and readout on the actual targets yield an active-party aggregate distribution, party-local distributions, or both.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Aligned targets and private views"] --> P["Prediction-Space Interface"]
    P -->|Cached validation distributions| S["Validation-Guided Edge Selection"]
    L["Held-out validation labels"] -.-> S
    S -->|Fixed edges and reliabilities| C["Reliability-Aware Consensus<br/>and Readout"]
    P -->|Inference-target distributions| C
    C --> O["Active-party and/or party-local distributions"]
```

### Key Designs

**1. Prediction-Space Interface: Share class semantics without standardizing encoders**

Each party predicts from its own node attributes and relations and uses post-softmax vectors as the collaboration interface. Raw inputs, hidden states, and inference logits are not needed for peer exchange. For instance, matrix factorization and a graph encoder may represent their inputs very differently, yet their outputs can be averaged if they describe the same target and refer to the same ordered set of classes. The method does not solve entity alignment or label-semantic conflicts, nor does it prescribe a shared model family for local training.

**2. Validation-Guided Edge Selection: Judge an edge by its validation utility in the current graph**

The active party first estimates each party's reliability from held-out validation accuracy, with a floor of $10^{-3}$. This is a party-level weighting signal, not sample-level confidence or probability calibration. Starting from the empty graph, the selector enumerates feasible one-edge extensions from the permitted undirected candidates, respecting the degree limit. For each tentative graph, it reruns all consensus steps and the target readout on cached validation distributions, keeping the highest-scoring extension as the candidate for that round.

Subject to the edge budget and degree limit, the first $m$ links are exempt from the gain threshold. After that, the best candidate is accepted only if it improves the current score by at least $\tau$. When $m=0$, even the first link must clear the threshold, so the selector can return an empty graph. A new edge can change both endpoints' neighbor mixtures as well as the contributors to the active readout and their weights. A fixed pairwise score therefore cannot substitute for rescoring. The search accepts at most $B$ links but can evaluate $O((B+1)|E_c|)$ extensions, where $E_c$ is the candidate edge set. It returns a feasible greedy solution, with no global optimality or approximation-ratio guarantee.

**3. Reliability-Aware Consensus and Readout: Separate party-local outputs from the active-party aggregate**

Let $\mathcal N_i(E)$ be party $i$'s neighbors in the communication graph, and $\bar r_j$ the floored validation reliability. Non-isolated parties start from their own distributions $P_i^{(0)}=P_i$ and update synchronously at each step:

$$
P_i^{(k+1)}(E)=\eta P_i^{(k)}(E)+(1-\eta)\sum_{j\in\mathcal N_i(E)}\frac{\bar r_j}{\sum_{\ell\in\mathcal N_i(E)}\bar r_\ell}P_j^{(k)}(E).
$$

The default is $\eta=0.85$ and one consensus step. An isolated party keeps its original prediction. The convex combination preserves valid class distributions; for fixed edges and weights, the influence of a prediction travels at most $K$ graph hops in $K$ steps. For $M$ targets and $C$ classes, bidirectional peer exchange on the selected set $\hat E$ costs $2|\hat E|KMC$ scalars, excluding validation collection and the active readout. This models payload, not measured network traffic.

Party-local readout uses each party's own post-consensus distribution, and its validation score averages accuracies equally across all parties, including isolated ones. The active readout aggregates non-isolated parties, weighting each by its validation reliability times the square root of one plus its degree, then normalizing. The empty-graph special case aggregates all parties, and the active party has no additional weight. The joint score weights active accuracy by $\lambda$ and mean party-local accuracy by $1-\lambda$. This distinction matters because changing the set of contributors can affect active-party accuracy even when no peer messages are sent.

### A Worked Example

Suppose predictors A, B, and C give positive-class probabilities of 0.90, 0.30, and 0.40 for a node, with only A–B connected. Under the default one-step update, A and B have one neighbor each, so there are no competing reliability weights; the probabilities become 0.81 and 0.39, while C stays at 0.40. The active readout combines only A and B, but the local score still counts C. Trying B–C changes both B's neighbor mixture and the set of active-readout contributors, so scoring requires the full validation set, not just a comparison of B and C for this node. This example illustrates the mechanism; the numbers are not experimental data.

### Loss & Training

Topology selection does not back-propagate into local predictors or learn a shared encoder. The main HGB suite defaults to $K=1$, $B=15$, a degree limit of 2, $m=5$, and $\tau=0.001$, with a refresh every 20 training epochs. MovieLens-5 uses $B=6$ and $m=2$, with one refresh at the final cached state. Both tracks score topologies using validation accuracy, but MovieLens ultimately reports test ROC-AUC. Test labels are not used to estimate reliability, select edges, or choose checkpoints.

## Key Experimental Results

### Main Results

The 15-party HGB Main setting includes 6 useful parties, while Hard includes 3; the other parties are controlled weak predictors. MovieLens-5 constructs 5 heterogeneous predictors over real rating records and splits those records chronologically into 70%/10%/20% training, validation, and test partitions, without treating unobserved ratings as negatives. The following entries are from Tables 1 and 3 of the main text and report mean ± standard deviation over five seeds. The MovieLens payload includes scalars consumed by the readout, including local use.

| Dataset and Metric | TA-DVFG | Full Mesh | Global Top-k | Communication Comparison |
| --- | --- | --- | --- | --- |
| ACM Hard, accuracy (%) | 85.54 ± 2.91 | 75.52 ± 5.04 | 85.50 ± 2.78 | 5.2 versus 105 links |
| DBLP Hard, accuracy (%) | 90.25 ± 1.14 | 88.01 ± 1.45 | 90.57 ± 1.04 | Global Top-k builds no peer routes |
| IMDB Main, accuracy (%) | 38.65 ± 0.86 | 28.49 ± 0.77 | 39.27 ± 0.87 | Both selective methods substantially outperform Full Mesh |
| MovieLens-5, ROC-AUC | 0.7516 ± 0.0010 | 0.7497 ± 0.0007 | 0.7487 ± 0.0017 | 3.20M, 10.00M, and 0.80M scalars, respectively |

On ACM Hard, TA-DVFG reaches 85.54% accuracy with 5.2 links on average, while Full Mesh reaches 75.52% with 105 links. In four of the six active-readout settings in Table 1, however, centralized Global Top-k has the higher mean. On MovieLens-5, TA-DVFG uses 68.0% less payload than Full Mesh. Its paired AUC difference relative to Adaptive Pairwise is only 0.00066, with a 95% t interval of $[-0.00075,0.00207]$, so the evidence does not establish a general accuracy advantage.

### Ablation Study

The first two rows summarize the fixed-state diagnostics in Section 5; the final two rows report the Table 4 replay under Protocol B at a common ceiling of 45 blocks. The latter constrains the union of direct links and each party's degree, with coverage and objectives distinct from the main suite. Each block contains $MC$ scalars, and actual usage need not reach the ceiling.

| Config or Comparison | ACM Hard | DBLP Hard | Note |
| --- | --- | --- | --- |
| Peer messages enabled versus disabled at fixed state | Mean local +1.85 percentage points | Mean local +2.67 percentage points | Fixed predictors, participants, topology, and weights |
| Learned graph versus mean of degree-preserving rewirings | Local +0.90 percentage points | Local +0.77 percentage points | Local objective under strict label ownership; joint intervals include zero |
| TA-DVFG | 44.02% local; 65.51% joint | 39.33% local; 63.36% joint | Table 4, Protocol B, means |
| BN + Mix | 52.19% local; 67.18% joint | 46.07% local; 67.55% joint | Table 4, Protocol B, recipient-specific neighbor and mixing weight |

### Key Findings

- Turning off messages at fixed state changes active accuracy by at most 0.20 percentage points, but the mean party-local decline is more pronounced. This supports separating participant selection for readout from peer exchange; it does not show that peer exchange is irreplaceable.
- Under Protocol B, reliability-ranked contributor broadcast also exceeds TA-DVFG, with mean joint scores of 67.90% and 67.70%. BN + Mix changes both neighbor choice and mixing weights, so its gains cannot all be attributed to weighting.
- With frozen predictors on ACM Hard, latent fusion with validation-based participant selection obtains 77.10%, compared with 85.60% for TA-DVFG, while a latent-fusion reference that knows the useful parties in advance reaches 88.93%. This does not establish an advantage over all representation fusion methods.

## Highlights & Insights

- Including the readout in the edge-selection objective distinguishes who has a useful prediction from where that prediction actually arrives. A collaboration system should report single-aggregate and recipient-level metrics separately, rather than only one consortium-wide average.
- Disabling messages while holding membership and weights fixed, then rewiring while holding membership and degrees fixed, provides complementary diagnostics. The former tests the effect of exchange; the latter asks whether edge arrangement adds value. Both are more informative than just comparing a sparse graph with a full mesh.

## Limitations & Future Work

- The method requires aligned targets, shared class semantics, and labeled validation data for selection. Party-level reliability is not sample-level calibration, and sharing only predictions does not provide a formal privacy guarantee.
- Sparse peer inference does not imply cheap edge selection. Enumerating extensions gets more expensive as the candidate graph grows. A next step is to test whether candidate screening can reduce validation compute without pruning links that are useful only in the context of the whole graph.
- HGB uses deliberately constructed weak parties, and MovieLens is not a real inter-organizational federation. Five-seed results and payload estimates do not establish production performance. This note relies on the main-text method, tables, and diagnostics; it does not independently verify the appendix proofs, the complete baseline matrix, or real network overhead.

## Related Work & Insights

- **vs FedMD / FedDF**: These methods also use compatible predictions to connect heterogeneous models, but focus on distillation or model fusion. TA-DVFG retains local models and decides which edges carry predictions at deployment.
- **vs centralized ensemble selection**: Global Top-k only needs to send selected distributions to one readout, fitting deployments that consume a single aggregate. When multiple recipients need updated predictions, broadcast, mixing weights, and peer links need to be compared on cost as well as utility.

## Rating

- Novelty: 4/5. The contribution is in rescoring the whole graph for a deployment objective, not in prediction consensus itself.
- Experimental Thoroughness: 4/5. Includes fixed-state diagnostics and stronger alternatives, but the deployment settings are largely controlled constructions.
- Writing Quality: 4/5. Distinguishes the historical main suite from the common-ceiling replay rather than treating them as one protocol.
- Value: 4/5. Provides empirical boundaries for choosing among centralized aggregation, broadcast, and peer deployment.
