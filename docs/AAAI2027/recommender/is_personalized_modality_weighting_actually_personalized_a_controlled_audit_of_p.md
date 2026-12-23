---
title: >-
  [Paper Note] Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Personalization Claims in Multimodal Recommenders
description: >-
  [AAAI 2027][Recommender Systems][Multimodal Recommendation] A controlled comparison of six weighting heads separates gains over shared modality weights from dependence on the original user–weight assignment.
tags:
  - AAAI 2027
  - Recommender Systems
  - Multimodal Recommendation
  - Per-User Modality Weighting
  - Permutation Testing
content_hash: 9180f77617dd1df8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/recommender/is_personalized_modality_weighting_actually_personalized_a_controlled_audit_of_p/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/recommender/is_personalized_modality_weighting_actually_personalized_a_controlled_audit_of_p/) for clean math rendering, diagrams, and cross-venue search.

# Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Personalization Claims in Multimodal Recommenders

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2608.05655](https://arxiv.org/abs/2608.05655)  
**Code**: [https://github.com/ziyi0227/personalized-modality-weighting-audit](https://github.com/ziyi0227/personalized-modality-weighting-audit)  
**Area**: Recommender Systems  
**Keywords**: multimodal recommendation, per-user modality weighting, permutation testing, ranking evaluation  
**Web**: [https://en.papernotes.org/AAAI2027/recommender/is_personalized_modality_weighting_actually_personalized_a_controlled_audit_of_p/](https://en.papernotes.org/AAAI2027/recommender/is_personalized_modality_weighting_actually_personalized_a_controlled_audit_of_p/)  

## TL;DR

A comparison of six weighting heads on a common recommender backbone finds that shuffling per-user weights can hurt rankings without the original model beating learned shared weights, which already account for most of the pairwise ranking gain.

## Background & Motivation

Short-video recommenders can use watch histories alongside frames, titles, and music. Systems such as M3CSR go further and estimate modality preference strengths for each user. Even when two people see the same videos, visual and textual signals can contribute in different proportions to their scores. This is intuitive, but recommenders already use user embeddings to match people with different content. Two users can therefore receive different visual relevance scores for the same video even if the mixture is shared.

A baseline with no content features conflates three gains: adding content, learning a common mixture, and assigning mixtures individually. Even a shuffle after training does not resolve this ambiguity: breaking a pairing the model has adapted to does not show that another weighting policy could not rank just as well. Watch ratios complicate the attribution further because they measure a response to the whole video, not which modality prompted it. **Core Idea**: test per-user weighting against a trained shared-weight model for utility, shuffle frozen weights to test dependence on the original assignment, and use a positive control with known preferences to verify that the audit responds to a planted signal.

## Method

### Overall Architecture

The audit takes item modality features, chronologically split user logs, and preference pairs constructed from those logs. A common scoring backbone keeps the comparisons matched, two contrasts distinguish a separately trained shared-weight baseline from an intervention on the same fitted model, and signal-implant calibration checks how to interpret the resulting gaps. At inference time the recommender produces candidate scores and rankings for each user; the audit reports paired gaps by dataset, weighting head, and metric rather than labels for users' true preferences.

### Key Designs

**1. Common scoring backbone: shared modality weights do not remove personalization from the recommender**

The six weighting heads use the same matrix-factorization scoring architecture, training examples, and evaluation protocol. Only the mechanism that generates the modality mixture changes. The model scores user $u$ and item $i$ by adding a weighted sum of modality similarities to the interaction-embedding dot product and the item bias. Each modality uses its own projections to align the user embedding and the item features, then computes their cosine similarity with a shared learned scale. Interaction-only BPR sets the modality weights to zero. The global-mixture model GM learns a single set of weights for all users but retains user embeddings and user-dependent modality scores. GM therefore removes individual mixtures, not individual matches to content, making it a better control than removing content entirely.

PUM learns a row of weights per user. ATT computes a bilinear attention gate from the shared collaborative embedding, and MWN feeds that embedding to a two-layer hypernetwork. LRG produces weights from an independent 8-dimensional user vector and shared basis vectors. ATTd and MWNd keep their respective gate forms but replace the gate input with a separately learned user embedding not read by the collaborative scoring path. The six heads and GM all start with uniform modality weights. Decoupling does not remove identity; it tests whether the effect depends on using the same user representation for gating and collaborative scoring. Another control, GMc, reads the item embedding with an MLP the same size as MWN's. All users get the same mixture for a given item, allowing a check of whether additional capacity alone improves the shared control.

**2. Two contrasts: separate ranking utility from dependence on the user–weight assignment**

Let $S$ be a ranking metric evaluated on the same candidates, $h_{\mathrm{real}}$ the per-user head evaluated normally, and $h_{\mathrm{shuf}}$ the same head evaluated after the weight permutation. The two gaps answer different questions:

$$
\Delta_U(h)=S(h_{\mathrm{real}})-S(\mathrm{GM}),\qquad
\Delta_I(h)=S(h_{\mathrm{real}})-S(h_{\mathrm{shuf}}).
$$

The utility gap $\Delta_U$ compares two separately fitted models and asks whether per-user weights improve on a shared mixture. For the identifiability gap $\Delta_I$, the trained model is frozen and user weights are permuted within each training-activity decile; recipients keep their collaborative embeddings and modality scores. The main experiments average 5 permutations per training seed. Stratifying by activity reduces the risk of mistaking differences in interaction counts for differences in modality preference. Permuting at test time prevents the model from adapting to the reassignment. Even a large $\Delta_I$ shows dependence on the original pairing, not recovery of users' true preferences, and does not imply $\Delta_U>0$.

**3. Signal-implant calibration: test whether the audit recovers known modality preferences**

Because preference strengths are not observable in natural logs, the authors divide users as evenly as possible between the first two modalities. Fixed random projections turn each item's modality representations into scores. Within each chronological split, each pair is independently selected with probability $\alpha$ and reordered by the scores on the user's assigned modality. Unselected and tied pairs retain their original ordering. The four probabilities are $0.25, 0.50, 0.75, 1.00$. Capture AUROC ranks users by the difference between their two PUM weights and uses the known modality assignments as binary labels; it is computed only for users with training pairs. This measures recovery of a planted grouping rather than preferences in natural logs. The dose-response experiment uses only seed 0 for each corpus.

In a separate Tsinghua ShortVideo experiment, the authors hold item pairs fixed and compare natural, user-specific, and shared labels. In the user-specific condition, half the users follow the visual score and half follow the text score. In the shared condition, every user follows an equal mixture of the two scores. Removing near-ties under the synthetic labeling rules leaves the same 205,303 test pairs in all three conditions. The authors run 5 training seeds on the same generated instance and apply 20 frozen permutations to each fitted PUM. Unlike the dose-response experiment, this positive control asks whether the original assignment beats both GM and its own shuffle when the labeling rule depends on the user, not just whether the learned weights recover the grouping.

### Loss & Training

Tsinghua ShortVideo and KuaiRand-27K use exposure pairs from the same user and temporal split, no more than 30 minutes apart and with a watch-ratio gap of at least 0.2. Duration is excluded from modality features. MicroLens-100K and Amazon-Baby pair observed interactions with unobserved items. The first two chronological splits per user supply training data and the final one is held out. The training splits cover about two-thirds of each history in the watch-ratio datasets and 80% in the binary-feedback datasets.

The heads use Adam to optimize the BPR pairwise ranking loss, using the same training pairs within a seed. The main matrix-factorization experiment uses 64-dimensional embeddings, a batch size of 8192, 15 epochs, a learning rate of $10^{-2}$, and weight decay of $10^{-6}$. PairAcc is the fraction of test pairs for which the preferred item scores strictly higher; ties count in the denominator but not as correct. For NDCG@20 and Recall@20, each test positive is ranked against 99 uniformly sampled candidates drawn with replacement from the full item pool. Past interactions, the positive itself, and duplicate candidates are not excluded, so these are not full-catalog metrics. The main comparisons use paired $t$-tests on differences across 5 training seeds, with Benjamini–Hochberg correction across the six heads per dataset and metric; the table of content gains for GM over BPR reports paired-test $p$-values.

## Key Experimental Results

### Main Results

Adding content with a global mixture raises PairAcc and sampled Recall@20 on all three short-video corpora, but sampled NDCG@20 rises on some and falls on others. The table shows GM−BPR in percentage points (pp), from Table 2 and the Amazon-Baby appendix subsection.

| Dataset | PairAcc | NDCG@20 | Recall@20 |
|---|---:|---:|---:|
| Tsinghua ShortVideo | +1.89 | −0.40 | +1.21 |
| KuaiRand-27K | +3.61 | −2.46 | +2.64 |
| MicroLens-100K | +3.50 | +1.83 | +5.86 |
| Amazon-Baby | +6.97 | +5.61 | +9.26 |

PairAcc gains from content are significant at $p<0.001$ on all three short-video corpora. On top of those gains, no per-user head beats GM on all three metrics across all three short-video corpora, and the few positive differences are at most 0.9 pp. KuaiRand-27K is a local exception: ATT and MWN beat GM on sampled NDCG@20 by 0.54 and 0.88 pp, respectively. ATT also beats its shuffle by 1.47 pp on that metric but has a negative utility gap on PairAcc on the same corpus. The conclusion depends on the metric rather than dividing heads into useful and useless ones.

### Ablation Study

The KuaiRand-27K PairAcc comparisons below come from Tables 3–4. They show how the story changes when the gate input is decoupled or when only the shuffle is considered. The final column uses GM−BPR PairAcc as its denominator and reproduces the percentages from Table 4; it does not report relative drops in ranking accuracy.

| Config | real−GM (pp) | real−shuf (pp) | Shuffle gap as share of content gain |
|---|---:|---:|---:|
| ATT | −0.69 | +4.64 | 128.5% |
| ATTd | −0.50 | +0.02 | 0.6% |
| MWN | +0.29 | +3.15 | 87.5% |
| MWNd | +0.26 | +0.01 | 0.2% |

On KuaiRand-27K, ATT has a PairAcc utility gap of −0.69 pp despite an identifiability gap of +4.64 pp; decoupling the gate input reduces the latter to +0.02 pp. This supports the explanation that coupling the gate to the shared representation can amplify the shuffle gap, but decoupling shrinks the gap less on Tsinghua ShortVideo, so the magnitude does not generalize across corpora. The paper describes KuaiRand-27K GMc PairAcc as roughly flat in the main text, while Appendix Table 7 gives −0.23 pp; NDCG@20 and Recall@20 in the same table change by −7.59 and −16.77 pp, respectively.

| Implant calibration (capture AUROC) | $\alpha=0.25$ | $\alpha=0.50$ | $\alpha=0.75$ | $\alpha=1.00$ |
|---|---:|---:|---:|---:|
| Tsinghua ShortVideo | 0.571 | 0.698 | 0.817 | 0.888 |
| KuaiRand-27K | 0.638 | 0.898 | 0.990 | 1.000 |
| MicroLens-100K | 0.501 | 0.537 | 0.655 | 0.896 |
| Amazon-Baby | 0.511 | 0.592 | 0.789 | 0.974 |

### Key Findings

- All four rows of Appendix Table 12 rise with implant probability, but results on MicroLens-100K and Amazon-Baby are near chance at the weakest setting. The single-seed calibration shows sensitivity to a strong signal; it does not guarantee detection of weaker natural preferences.
- In the fixed-pair positive control, under the user-specific condition PUM has a +2.30 pp utility gap, a +2.91 pp identifiability gap, and a mean capture AUROC of 0.890. Both intervals include zero under natural and shared labeling (Table 13).
- The 18 mean utility gaps for per-user heads on Amazon-Baby are all negative. With LightGCN on Tsinghua ShortVideo, ATT's mean utility gap is +0.26 pp with a 95% interval of [−0.10, +0.62] pp, whereas the shuffle gap is +1.19 pp (Tables 10–11).

## Highlights & Insights

- The shared baseline retains personalized user–item scores and restricts only the cross-modal mixture. This makes it possible to measure the incremental gain from individual mixtures without crediting the gate for every gain from adding modality features.
- Within-stratum permutation and gate decoupling are distinct interventions: permutation measures assignment dependence for one fitted model, while decoupling tests how that dependence varies with the representation pathway. Neither can replace the separately trained baseline; together the controls explain why a head can be sensitive to shuffling without outperforming a shared mixture.
- The authors recommend reporting a statistically significant positive utility gap on at least two independent corpora to support an effectiveness claim, alongside the shuffle contrast. The protocol transfers to other systems that generate auxiliary parameters by identity: preserve the recipient's representation, swap only those parameters, and train a shared alternative to test incremental utility.

## Limitations & Future Work

- The principal findings concern six explicit, static weighting heads on a common backbone, not session-dependent weights or all fusion architectures. The appendix also tests full MGCN on the original Amazon-Baby split with full-catalog ranking. The Recall@20 utility and binding gaps are +0.012 and −0.014 pp, and both intervals include zero. That setting does not directly replicate the main experiments' sampled rankings.
- Watch ratio and binary interactions are proxies, not direct observations of modality preference. Users in the lowest training-activity group do not establish true deployment cold-start performance. Even within an activity stratum, a shuffle may create embedding–weight combinations unseen by the model.
- Natural experiments with missing modalities, counterfactual exposure logs, or session traces could offer supervision about modality use. Calibrating across multiple generated instances and training seeds would better characterize weak-signal detection. Sampled and full-catalog ranking results should also be checked separately.

## Related Work & Insights

- **vs M3CSR**: M3CSR estimates modality preference strengths within its recommender. This paper isolates the incremental utility of the assignment and dependence on that assignment in a common scoring architecture; it does not replace an empirical comparison inside the original M3CSR system.
- **vs VBPR**: VBPR adds visual content to ranking with implicit feedback and asks whether that content improves recommendation. This audit asks whether users still need different mixing proportions when models already use content and match it differently to each user.
- **vs fixed-model permutation importance**: A fixed-model permutation measures how much predictions rely on an input. Training a shared control addresses a separate counterfactual: would rankings be worse if the weights had not been learned per user in the first place?

## Rating

- Novelty: 4/5. Combining two familiar controls exposes a case in which permutation alone is misleading.
- Experimental Thoroughness: 4/5. The study covers multiple corpora, six heads, and positive controls, but weak-signal calibration and original-system replication remain limited.
- Writing Quality: 4/5. The paper distinguishes the shared-weight and no-modality baselines and clarifies what each gap means.
- Value: 4/5. The shared baseline and permutation transfer directly to audits of other per-user weighting modules.
