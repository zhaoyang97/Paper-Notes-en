---
title: >-
  [Paper Note] CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection
description: >-
  [AAAI 2027][Time Series][Multivariate Time Series] CoRE retrieves normal references using the preceding context and ranks first in 14 of 15 main benchmark comparisons.
tags:
  - AAAI 2027
  - "Time Series"
  - Multivariate Time Series
  - Context-Dependent Anomalies
  - Normal Reference Retrieval
content_hash: 2f8d4f35a7fc10eb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_/) for clean math rendering, diagrams, and cross-venue search.

# CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10399](https://arxiv.org/abs/2612.10399)  
**Area**: Time Series  
**Keywords**: multivariate time series, context-dependent anomalies, normal reference retrieval, compatibility learning  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_/](https://en.papernotes.org/AAAI2027/time_series/core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_/)  

## TL;DR

CoRE selects normal references using the preceding operating state and its evolution, then combines response deviation and context incompatibility scores, ranking first in 14 of 15 main comparisons across five multivariate time series benchmarks.

## Background & Motivation

In sensor monitoring, a window that looks normal in isolation may not be normal given what preceded it. Reconstruction-based detectors can reconstruct anomalous windows well; representation-based detectors such as PaAno and MEMTO instead measure the distance from a test sample to a memory of normal responses. But if that memory pools all operating regimes, a close match can simply mean the response occurred normally somewhere else, not that it fits the regime under observation.

Selecting references by past state alone is not enough either. At the same liquid level, for example, the expected next readings can differ depending on whether the level has been rising or has just begun to fall. Yet if both trends and states define neighborhoods from the start of training, short-term variation may split samples that belong to the same operating regime. The goal is not to compress all normal responses into a tighter cluster, but to select references that distinguish trends within a regime without losing the distinction between regimes.

**Core Idea**: Organize normal contexts and responses by state, then refine local regions by evolution; at test time, let only the preceding context select the references, not the response under evaluation.

## Method

### Overall Architecture

The input is a response window ending at the current timestamp and several earlier-ending history windows. Context–Response Encoding extracts the current response, historical state, and historical evolution; training then runs State Compatibility Learning and Evolution-Guided Refinement before storing normal responses in a reference bank. At inference, Contextual Retrieval and Dual Scoring uses the learned projections and fixed reference bank to score each response window, then averages scores from windows covering the same timestamp to produce timestamp-level anomaly scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["History and response windows"] --> B["Context–Response Encoding"]
    B -->|Training: normal samples| C["State Compatibility Learning"]
    C --> D["Evolution-Guided Refinement"]
    D -->|Training outputs| M["Projections, reference bank<br/>and score statistics"]
    M --> E["Contextual Retrieval<br/>and Dual Scoring"]
    B -->|Inference: test representations| E
    E --> F["Timestamp-level anomaly scores"]
```

### Key Designs

**1. Context–Response Encoding: Represent the current response, historical state, and historical evolution separately**

The response is a window of length $L$ ending at $t$, and the history consists of $H$ windows ending at $t-H\delta,\ldots,t-\delta$. Reversible instance normalization (RevIN) is applied independently to each variable in each window. A shared dilated temporal convolutional network (TCN) extracts per-variable features, which are pooled over time and augmented with variable identity embeddings. The encoder then aggregates neighboring information on a learned sparse directed variable graph: the graph determines which variables can send messages, a window-dependent gate determines how much to incorporate, and a residual path preserves the variable's own temporal features. The response encoding therefore retains individual variable representations rather than collapsing them into one vector.

The same response encoder processes the history windows. A shared gated recurrent unit (GRU) then reads each variable's features across those windows in order, and its final hidden state summarizes the historical state. In parallel, the evolution branch subtracts the first and penultimate historical representations from the last, applies per-variable $\ell_2$ normalization to each difference, then concatenates and projects them. The two differences describe the overall direction and the latest direction, respectively. The state summary describes the operating regime, while the differences indicate how it has been changing; neither branch takes the current response window's encoding as input.

**2. State Compatibility Learning: Match a normal response to a local region**

Pooling and normalizing the per-variable state features gives a fixed state descriptor. Within each mini-batch, descriptor similarity identifies the nearest and farthest other samples. The state and response embeddings used for comparison come from separate trainable projections and are normalized onto the same unit sphere, where the distance is $d(u,v)=1-u^\top v$. The state-structuring loss penalizes similar pairs only outside their positive margin and dissimilar pairs only inside their negative margin, so nearby samples need not coincide. A batch variance regularizer also penalizes dimensions with too little variation.

Each sample's state anchor is the normalized, softmax-weighted average of the state embeddings of that sample and its nearest neighbors, weighted by descriptor similarity. A normal response is pulled toward its own regional anchor and pushed away from anchors of state-dissimilar samples. The association loss stops gradients through the anchors, so responses do not directly reshape the context geometry. A regional anchor can accommodate several normal responses to similar historical states without forcing every context–response pair to the same point.

**3. Evolution-Guided Refinement: Rebuild neighborhoods by trend within similar regimes**

Refinement starts from the state-stage projections. The historical evolution projection is added to the state projection before normalization to form the evolution-aware context embedding. Fixed state descriptors still define the candidate neighborhood, and only within that neighborhood are the most and least similar samples selected again using evolution descriptors. Two contexts can therefore be neighbors at the state stage but become a negative pair during refinement if their trends differ. After recomputing anchors from evolution neighbors, the response is pulled toward the matching refined anchor and pushed away from incompatible ones.

The preservation constraint only penalizes an evolution-aware embedding outside its margin from the coarse state anchor, leaving room for rearrangement inside the region. Stopping gradients through the target anchor does not freeze its value throughout refinement: the state projection is still updated. The point of the coarse-to-fine schedule is thus not to lock the first stage in place, but to learn new distinctions within a bounded state structure.

**4. Contextual Retrieval and Dual Scoring: Select references with the history, then score the response**

The reference bank uses normal training responses. The method clusters flattened and normalized response features and retains the actual response closest to each cluster center rather than storing synthetic centers. Each record contains two representations: an embedding in the shared compatibility space as the retrieval key, and a variable-wise response representation for measuring deviation. At test time, only the evolution-aware context embedding queries the bank, ranking normal responses by cosine similarity and returning the top $K_m$; the current response does not participate in this ranking. Compatibility is a learned relative ranking, not a manually assigned regime label or a hard cutoff.

For each candidate, averaging the cosine distances between the test response and its reference across variables gives $d_R$. If $I_t$ contains the retrieved indices, the reference-deviation score aggregates those distances with a temperature-controlled soft minimum:

$$
s_{\mathrm{ref}}(t)=-\tau_m\log\left[\frac{1}{|I_t|}\sum_{j\in I_t}\exp\left(-\frac{d_R(Z_t^R,Z_j^R)}{\tau_m}\right)\right].
$$

Close candidates have more influence, so several normal response modes need not be averaged into one template. The other score, $s_{\mathrm{com}}(t)$, is the cosine distance between the current response embedding and the evolution-aware context embedding. After each score is normalized using statistics estimated from normal training data, the window score adds the incompatibility term weighted by $\lambda_c$ to the reference-deviation term. Even if a reference is close to the test response in the variable-wise space, the context and response can still disagree in compatibility space; the two scores are not redundant.

### A Worked Example

Consider routine liquid-level monitoring. With the default settings, 4 history windows plus 1 response window span 192 timestamps, and adjacent windows overlap by 32 timestamps. If both earlier and recent changes point to a rising level, the model can prioritize normal references compatible with that trend among regimes with similar levels. If the measured response is typical only in a different normal regime, a similarly shaped response may exist in the full bank without entering the candidate set for the current context. This illustrates the decision process; it is not a reported retrieval example.

### Loss & Training

Pretraining on normal data first reconstructs responses, then trains the context-state encoder to predict the paired response representation, with 8 epochs for each stage. The second stage freezes the response encoder and predicts the representation rather than the raw readings. Both auxiliary heads are discarded afterward. Compatibility learning keeps the encoders frozen: the state-structuring and state–response association losses first update the state and response projections, then the state-region preservation, evolution-structuring, and evolution–response association losses jointly update all three projection heads.

The explicit evolution-structuring loss in Appendix A.2, Equation (29), does not include the coarse-stage variance term. The two compatibility stages each run for 20 epochs with a batch size of 256 and learning rates of $10^{-3}$ and $10^{-4}$, respectively. The default reference memory ratio is 10%, with $K_m=128$ retrieved responses, a soft-min temperature of $\tau_m=0.1$, and fusion weight $\lambda_c=0.2$. Inference does not use either pretraining error.

## Key Experimental Results

### Main Results

Table 1 compares five real-world benchmarks and 10 baselines. VUS-PR and VUS-ROC evaluate scores across detection thresholds and temporal tolerances. Affiliation-F1 (Aff-F1) evaluates predictions in temporal zones associated with individual ground-truth events, and the paper reports the maximum over a threshold sweep. Appendix B.3 specifies that point adjustment, which would mark an entire anomaly range as predicted after a hit, is not used. Values are on the paper's percentage scale and differences are in percentage points; the comparator is the strongest baseline in each row, not necessarily the best result elsewhere.

| Dataset | Metric | CoRE | Strongest baseline | Difference |
|---|---|---:|---|---:|
| SWaT | VUS-PR | 65.81 | CAROTS 63.06 | +2.75 |
| SWaT | VUS-ROC | 86.28 | PaAno 86.06 | +0.22 |
| SWaT | Aff-F1 | 85.63 | CrossAD 77.53 | +8.10 |
| PSM | VUS-PR | 71.96 | CAROTS 67.99 | +3.97 |
| PSM | VUS-ROC | 84.19 | CAROTS 80.19 | +4.00 |
| PSM | Aff-F1 | 88.32 | CrossAD 86.65 | +1.67 |
| SMD | VUS-PR | 48.89 | IGAD 47.01 | +1.88 |
| SMD | VUS-ROC | 90.42 | IGAD 88.12 | +2.30 |
| SMD | Aff-F1 | 90.07 | GBOC 89.48 | +0.59 |
| MSL | VUS-PR | 35.02 | CrossAD 32.27 | +2.75 |
| MSL | VUS-ROC | 84.13 | CrossAD 80.90 | +3.23 |
| MSL | Aff-F1 | 87.88 | PaAno 89.14 | −1.26 |
| SMAP | VUS-PR | 31.45 | CAROTS 28.27 | +3.18 |
| SMAP | VUS-ROC | 69.81 | IGAD 69.09 | +0.72 |
| SMAP | Aff-F1 | 87.92 | GBOC 86.41 | +1.51 |

CoRE exceeds the strongest listed VUS-PR baseline on all five datasets, but its MSL Aff-F1 of 87.88 is below PaAno's 89.14.

### Ablation Study

Values are VUS-PR (%) from Table 2. Global matching uses only reference deviation, so comparing it with the full model does not isolate a single change. State-only retrieval, direct joint learning, and the full model all use dual scoring and provide a more informative comparison of the training schedule.

| Config | SWaT | PSM | SMD | Note |
|---|---:|---:|---:|---|
| Global matching | 35.46 | 51.33 | 21.72 | No context restriction; reference deviation only |
| State-only retrieval | 53.44 | 60.89 | 43.55 | Learns state compatibility without evolution refinement |
| Direct joint learning | 51.65 | 58.07 | 44.11 | Learns state and evolution jointly from the start |
| Reference deviation only | 52.91 | 64.73 | 43.50 | Does not include the context incompatibility score |
| Context incompatibility only | 36.72 | 45.62 | 45.46 | Does not include the reference-deviation score |
| Full model | 65.81 | 71.96 | 48.89 | Coarse-to-fine learning with dual scoring |

### Key Findings

- Direct joint learning trails state-only retrieval on SWaT and PSM but is slightly better on SMD (44.11 vs. 43.55). Coarse-to-fine learning leads on all three. This supports staged refinement without establishing that joint learning always damages state structure.
- Dual scoring outperforms either component alone on all three ablation datasets. The paper describes context incompatibility as the weaker standalone signal, but SMD is an exception in Table 2: incompatibility alone scores 45.46, compared with 43.50 for reference deviation alone.
- Figure 4 shows that increasing retrieval count or bank size brings limited benefit once the bank covers normal modes adequately; the fusion weight matters more. The five-seed results in Appendix C.8 cover only SWaT, PSM, and SMD, with a maximum CoRE standard deviation of 0.71 percentage points across nine dataset–metric combinations.

## Highlights & Insights

- Separating retrieval keys from comparison features avoids asking one vector to represent both whether the history fits and whether the responses look alike. Bank entries can be traced to real training windows rather than just prototype coordinates.
- State neighbors can still be negative pairs by trend during refinement. This preserves the candidate boundary provided by state similarity without treating the same state as evidence of the same trend.
- Context-conditioned retrieval can be integrated into other detectors. In Table 3 on SWaT, the VUS-PR of PaAno, GBOC, and CrossAD rises from 29.56, 50.06, and 48.25 to 54.93, 56.88, and 59.31, respectively. This transfer evidence is limited to one benchmark and does not establish a gain on every dataset.

## Limitations & Future Work

- A fixed bank assumes that normal training data cover the main operating regimes at deployment. Novel regimes, rare normal modes, and sustained drift are not necessarily anomalies; future evaluations could measure low retrieval confidence separately from high anomaly scores rather than adding new modes directly to the normal bank.
- History windows end earlier but share some raw observations with the response window by default. Overlap averaging can also assign a score to a timestamp from a window that ends later. Offline timestamp scoring thus does not establish online alerting at the same latency; false-alarm rates and delays could be measured using only windows that have already ended.
- A threshold sweep for Aff-F1 measures performance given a suitable threshold, but does not yield a deployment threshold without labels. The controlled results in Appendix C.5 also show that CoRE's advantage does not extend to every response-shape anomaly.

## Related Work & Insights

- **vs PaAno**: Both store normal response representations, and PaAno directly informs CoRE's compact response bank. CoRE changes the query condition so that the preceding context selects the comparison set, rather than relying solely on the test response's distance from globally normal patterns.
- **vs CrossAD**: CrossAD focuses on cross-scale reconstruction, while CoRE detects anomalies through reference deviation and compatibility. Replacing CrossAD's global prototypes with context-compatible references preserves its reconstruction-based detection approach.

## Rating

- Novelty: 4/5. It builds on existing memory banks but uses coarse-to-fine context compatibility to limit references, addressing a concrete failure mode.
- Experimental Thoroughness: 4/5. Main comparisons, ablations, integrations, and multi-seed results complement one another; detection at practical online latencies remains untested.
- Writing Quality: 4/5. The method and appendix are easy to cross-reference, but some claims need to be checked against individual table entries.
- Value: 4/5. The method offers a concrete design for time series monitoring across operating regimes, with benefits that depend on coverage of normal histories.
