---
title: >-
  [Paper Note] Dual-Space Discrepancy Sampling for Explainable Federated Active Learning
description: >-
  [AAAI 2027][Optimization & Theory][Federated Active Learning] FedMADS selects annotation queries using latent and predictive local–global discrepancies, leading 11 of 12 IID rule-metric comparisons by checkpoint mean.
tags:
  - AAAI 2027
  - Optimization & Theory
  - Federated Active Learning
  - Logic Rules
  - Information Bottleneck
content_hash: 5fa0ee1dfcb0f8d5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/dual-space_discrepancy_sampling_for_explainable_federated_active_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/dual-space_discrepancy_sampling_for_explainable_federated_active_learning/) for clean math rendering, diagrams, and cross-venue search.

# Dual-Space Discrepancy Sampling for Explainable Federated Active Learning

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.09536](https://arxiv.org/abs/2612.09536)  
**Area**: Optimization  
**Keywords**: federated active learning, logic rules, information bottleneck, dual-space discrepancy, annotation budget  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/dual-space_discrepancy_sampling_for_explainable_federated_active_learning/](https://en.papernotes.org/AAAI2027/optimization/dual-space_discrepancy_sampling_for_explainable_federated_active_learning/)  

## TL;DR

FedMADS uses latent representation discrepancy and predictive cross-entropy between client and global models to choose samples for annotation, achieves the highest checkpoint mean in 11 of 12 independent and identically distributed (IID) rule-metric comparisons, and bounds score regret for a single acquisition round.

## Background & Motivation

Federated learning lets several clients train a shared model, but it does not solve the problem of labeling local data. Federated active learning (FAL) has to decide which labels are worth querying under a limited budget. Local-Entropy measures hesitation in the local model; FedAL combines local and global predictions to measure uncertainty; KSAS compares the two models' predictions directly. These methods use federated information to different degrees, but they still work with final class probabilities.

In rule-based explainable federated learning (XFL), a classification and its explanation are not the same thing. Two models can pick the same class but respond differently in the concept-related representation that supports rule extraction. Conversely, similar internal responses do not guarantee similar class distributions. Classification confidence alone can miss the former disagreement, while latent discrepancy alone can miss the latter. The goal is not to introduce a rule extractor, but to change the labeled data available to the existing extractor and classifier.

**Core Idea: Compare both the rule-related representations and the class predictions of the local and global models on each client, so an unresolved discrepancy in either channel can influence annotation priority.**

## Method

### Overall Architecture

At the start of each round, a client has its retained local checkpoint, the server's global checkpoint, and its own unlabeled pool. Both checkpoints stay frozen during acquisition: two-channel readout retrieves intermediate representations and final class probabilities from the same candidates, dual-space scoring compares the checkpoints, and fixed-budget selection outputs a local batch for annotation. Once labels return, the client updates its training data and runs the existing LR-XFL procedure. The server aggregates model updates and explainer information as before; it does not receive candidates, labels, or acquisition scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Local pool and frozen checkpoints"] --> B["Two-Channel Readout"]
    B --> C["Dual-Space Scoring"]
    C --> D["Fixed-Budget Selection"]
    D --> E["Batch for annotation"]
    E -->|Local labels returned| F["Local training and server aggregation"]
```

### Key Designs

**1. Two-Channel Readout: Separate rule-related responses from class probabilities**

LR-XFL uses EntropyLinear to process weighted input concepts and a concept mask to select which input concepts are used in rule extraction. FedMADS does not compare the rules or masks directly; it reads the class-specific hidden responses from EntropyLinear before LeakyReLU. With $N$ candidates, $C$ classes, and hidden width $d$, the response tensor has shape $[N,C,d]$. Flattening the last two dimensions and applying softmax over the $M=Cd$ coordinates of each candidate yields the local and global latent distributions $r_i,r_g$. Normalization makes the comparison about relative responses without treating them as class probabilities.

The other channel applies softmax directly to the checkpoints' final logits, yielding class distributions $\pi_i,\pi_g$. A single forward pass per checkpoint yields both outputs, but their coordinates mean different things: the first indexes a flattened rule-related layer, while the second indexes labels. The latent comparison presumes coordinate alignment between local and global checkpoints. If a coordinate represents different things in the two models, a large latent discrepancy need not reflect a disagreement relevant to the rules.

**2. Dual-Space Scoring: Keep both predictive uncertainty and disagreement with the global model**

The information bottleneck (IB) motivates the score. The authors model the intermediate channel as a finite discrete code $Z$ produced from the input, aiming to compress input information while retaining label information. They introduce a strictly positive reference distribution for each channel. Equations (5)–(8) rewrite the mutual information terms by adding and subtracting reference log probabilities, then drop nonpositive terms and bound marginal latent entropy by $\log M$. This leaves a latent-reference KL divergence and a predictive cross-entropy in the upper bound. The population-level bound motivates the score; it does not give the actual contribution of each sample to the IB objective.

FedMADS computes the local-to-global latent KL divergence for each unlabeled candidate, then adds global predictive cross-entropy weighted by the local class probabilities. Neither the label nor the true client conditional label distribution is available during scoring, so the local prediction serves as a proxy. The equation omits fixed client and round indices; $H(p,q)$ is the mean negative log probability of $q$ weighted by $p$:

$$
s_{\mathrm{impl}}(x)=D_{\mathrm{KL}}(r_i\|r_g)+\beta H(\pi_i,\pi_g),
\qquad H(\pi_i,\pi_g)=H(\pi_i)+D_{\mathrm{KL}}(\pi_i\|\pi_g).
$$

Even when the class distributions agree, an uncertain local prediction can yield a large predictive term. That term also rises when the local checkpoint puts mass on a class that the global checkpoint considers unlikely. Predictive KL alone is zero when the two distributions agree. The latent term separately captures differences in the relative emphasis on rule-related coordinates, without waiting for the class distributions to diverge.

**3. Fixed-Budget Selection: Frozen checkpoints reduce the batch objective to sorting**

Scores do not change as the batch is formed, and the mean of a fixed-size batch contains no interaction terms between candidates. Each client therefore selects the $b$ highest-scoring samples without recomputing the utility of remaining candidates after each selection. Local annotation then moves the selected samples from the unlabeled pool to the labeled set. Acquisition adds no communication messages, but both checkpoints still have to process the pool. A heap stores the top $b$ scores using $O(b)$ score storage, excluding memory for the forward passes.

Theorem 1 compares that batch against an unobservable conditional score: only the local proxy in the predictive term is replaced by the true conditional label distribution; the latent term stays the same. Let $\delta(x)$ be the total variation distance between the local proxy and the true conditional distribution, and $B(x)$ the range of the global negative log class probabilities. Every candidate's score error is at most $\varepsilon=\beta\max_x B(x)\delta(x)$. Appendix A first uses total variation to bound pointwise score error, then compares the two maximizing batches: converting their scores from one criterion to the other incurs at most $2\varepsilon$ in total. The regret in mean reference score is therefore at most $2\varepsilon$. If the gap between the $b$th and $(b+1)$th implemented scores strictly exceeds $2\varepsilon$, no perturbation within the bound can swap a candidate across the cutoff, and the two batches are identical.

### A Worked Example

Consider a round with one annotation slot. For candidate A, both checkpoints confidently predict the same class but have very different intermediate response distributions for rule extraction, so the latent term can move A up the ranking. Candidate B has similar intermediate responses, but the client assigns much more probability than the federation to one class, so the predictive term can move B up. The choice depends on the scores and $\beta$, not on knowing the correct label in advance. The selected candidate joins the current round's training set once it is labeled; the other remains in the pool and is scored again with new checkpoints next round. This illustrates the mechanism rather than reporting a measured result.

### Loss & Training

FedMADS only changes acquisition; it does not add the acquisition score to the training loss. All comparisons retain LR-XFL training, rule extraction, and aggregation. Appendix B.2 specifies full-batch client training with AdamW and a learning rate of $10^{-2}$. The main experiments select $\beta\in\{0.1,1,10,100\}$ on the validation set, while the matched ablation fixes the dual-space weight at $\beta=0.1$.

The experiment uses a random 70% / 15% / 15% train, validation, and test split and allocates the training data across 10 clients. Each client starts with 5% of its local training data labeled. Over 5 rounds, each client queries 5 labels per round, adding 50 per round and 250 overall across the federation, excluding warm-start labels.

## Key Experimental Results

### Main Results

The six benchmarks are MNIST, MIMIC-II, V-Dem, CUB200, Credit Card, and Electricity. Model accuracy compares global predictions with test labels. Rule accuracy measures binary macro-F1 for each class rule against one-versus-rest ground truth and averages over classes. Rule fidelity instead takes the global predictions as the reference and averages per-class binary agreement. High fidelity does not imply high agreement with ground truth.

The table selects IID rule results from Table 1 and Dirichlet label-skew results from Table 2 ($\alpha=0.1$). The standard deviations in Table 1 come from six checkpoints on a learning curve (0, 50, 100, 150, 200, and 250 new labels); those in Table 2 come from the trajectory means of 10 random seeds. Differences use the displayed means and are in percentage points (pp).

| Setting | Dataset | Metric | FedMADS (%) | Strongest baseline (%) | Difference (pp) |
|---|---|---|---:|---|---:|
| IID | MNIST | Rule accuracy | 93.0 ± 2.3 | Random 90.4 ± 0.6 | +2.6 |
| IID | MIMIC-II | Rule accuracy | 56.5 ± 6.0 | KSAS 51.4 ± 4.0 | +5.1 |
| IID | V-Dem | Rule accuracy | 89.5 ± 3.7 | Local-Entropy 84.7 ± 1.3 | +4.8 |
| IID | CUB200 | Rule accuracy | 64.6 ± 9.0 | KSAS 65.2 ± 9.7 | −0.6 |
| Label skew | V-Dem | Rule accuracy | 66.3 ± 5.3 | Random 56.4 ± 12.5 | +9.9 |
| Label skew | V-Dem | Rule fidelity | 67.0 ± 6.9 | Random 56.8 ± 14.3 | +10.2 |
| Label skew | Credit Card | Rule fidelity | 65.8 ± 11.3 | FedAL 64.2 ± 9.7 | +1.6 |
| Label skew | Electricity | Rule fidelity | 60.3 ± 6.9 | Random 57.1 ± 8.0; FedAL 57.1 ± 5.5 (tied as displayed) | +3.2 |

### Ablation Study

Table 8 in Appendix B.4 compares latent KL only, predictive cross-entropy only, and the dual-space score, sharing the initial split, warm start, and training configuration within each seed. The six-checkpoint mean for each seed is the statistical unit. Rule fidelity is reported as the mean and sample standard deviation across seeds; the rightmost column gives the paired difference between dual-space and the control, with pointwise 95% paired $t$ intervals.

| IID dataset | Config | Rule fidelity (%) | Dual-space gain (pp, 95% CI) |
|---|---|---:|---|
| MNIST | Latent-only | 97.24 ± 2.51 | +1.49 [0.31, 2.67] |
| MNIST | Prediction-only | 98.48 ± 1.87 | +0.25 [−0.32, 0.82] |
| MNIST | Dual-space | 98.74 ± 1.88 | — |
| Credit Card | Latent-only | 58.32 ± 14.70 | +4.16 [−0.05, 8.38] |
| Credit Card | Prediction-only | 60.82 ± 16.22 | +1.67 [−0.85, 4.18] |
| Credit Card | Dual-space | 62.49 ± 16.78 | — |

The phrase “95.01% / 49.99% warm start” in Section 4.2 is easy to misread. Appendix B.4 clarifies that these are rule-fidelity values at zero queries, not initial label fractions. The table retains the reported paired gains rather than recomputing them from rounded display means.

### Key Findings

- Under IID splits, FedMADS achieves the highest checkpoint mean in 11 of 12 rule-metric comparisons. The only exception is CUB200 rule accuracy. The text accompanying Figure 2 reports better model-accuracy learning curves on all six datasets; Table 1 quantifies only the rule metrics.
- In the matched ablation, dual-space outperforms latent-only on all 10 MNIST seeds, but its interval against prediction-only crosses zero. Both Credit Card intervals cross zero. The results support a benefit from the prediction term over latent-only but do not establish that adding the latent term reliably improves both datasets.
- Under label skew, every method reaches 99.8% model accuracy on Credit Card, yet rule fidelity still distinguishes them. In the Appendix B.3 benchmark, mean acquisition CPU time for FedMADS is 0.093 seconds per round, above prediction-only baselines at 0.026–0.044 seconds and below Local-Coreset at 0.107 seconds and LoGo at 0.314 seconds.

## Highlights & Insights

- Local and global checkpoints supply both predictions and the references needed for acquisition. Reading existing intermediate responses fits the training workflow more directly than generating and comparing rules for each candidate, though a high score does not say which rule will change.
- The analysis separates a near-optimal batch value from recovery of exactly the same batch. With a wide enough cutoff margin, reordering points within the selected set does not affect membership.
- Other active learning settings with an explanation channel could start by checking coordinate alignment between models, then test whether candidates with identical predictions can differ in their explanation-related representations. An arbitrary hidden layer should not be assumed suitable for comparison.

## Limitations & Future Work

- Experiments use a single LR-XFL backbone. The meaning of latent KL remains to be tested with misaligned concept coordinates, differing client architectures, or feature shift. Non-IID experiments cover only Dirichlet label skew on three datasets, not heterogeneity in general.
- The theorem compares acquisition scores for fixed checkpoints and a fixed pool, not accuracy, fidelity, or label complexity after several training rounds. The sensitivity radius depends on an unknown conditional distribution, so it is not directly available as an online certificate. Independent candidate scores also leave batch redundancy unchecked.
- Further comparisons could vary feature shift separately from label skew under the same budget and measure the effects of alignment, probability calibration, and batch coverage on rule metrics. Running the matched ablation on more datasets would help distinguish a stable latent-term benefit from trajectory variation.

## Related Work & Insights

- **vs FedAL / KSAS**: Both consult local and global predictions during acquisition without explicitly comparing rule-related representations. FedMADS retains both local predictive entropy and prediction disagreement and adds latent KL, at the cost of requiring comparable internal coordinates and taking longer to score.
- **vs LR-XFL**: LR-XFL learns and aggregates logic rules, while FedMADS changes which data are labeled and when. The methods are complementary; gains from acquisition do not establish a new rule extraction algorithm.
- **vs LoGo**: LoGo uses clustering and predictive entropy to account for diversity. FedMADS avoids pairwise candidate comparisons through additive scores, but does not guarantee coverage of distinct modes within a batch.

## Rating

- Novelty: 4/5. Uses both rule-related representations and class predictions for client acquisition, unlike prediction-only local–global comparisons.
- Experimental Thoroughness: 4/5. Tests six IID benchmarks, plus label skew and matched ablations, but uses one backbone.
- Writing Quality: 4/5. Explains the acquisition procedure, reference score, and scope of the proof; the warm-start wording in the main text could be clearer.
- Value: 4/5. Offers an acquisition strategy for explainable federated learning that adds no messages and has clearly stated applicability conditions.
