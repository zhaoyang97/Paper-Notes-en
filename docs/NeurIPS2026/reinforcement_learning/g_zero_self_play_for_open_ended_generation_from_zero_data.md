---
title: >-
  [Paper Note] G-Zero: Self-Play for Open-Ended Generation from Zero Data
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Reinforcement Learning][Self-Evolving LLMs] G-Zero uses Hint-δ to measure how a hint changes the likelihood of the Generator's original answer, trains a Proposer with GRPO, and trains unassisted generation with length-normalized DPO. Both models improve on the seven-metric average after two rounds, but not on every metric.
tags:
  - NeurIPS 2026
  - Others
  - Self-Evolving LLMs
  - Verifier-Free RL
  - Self-Play
  - DPO
  - GRPO
date: 2026-10-30
content_hash: 3a820fda6c7d0e0d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/) for clean math rendering, diagrams, and cross-venue search.

# G-Zero: Self-Play for Open-Ended Generation from Zero Data

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09959](https://arxiv.org/abs/2605.09959)  
**Code**: [https://github.com/Chengsong-Huang/G-Zero](https://github.com/Chengsong-Huang/G-Zero)  
**Area**: Reinforcement Learning  
**Keywords**: Self-Evolving LLMs, Verifier-Free RL, Co-Evolutionary Game, Hint-δ, Direct Preference Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/)  

## TL;DR
G-Zero trains a Proposer on how much hints change the likelihood of original answers, then pairs assisted with unassisted answers to train a Generator to answer independently; both pretrained models improve on the seven-metric average after two rounds.

## Background & Motivation
In closed-domain tasks like math reasoning, answer correctness can tell a model whether a round of self-play helped. For writing or advice, there is rarely one correct answer. A model judge can provide feedback, but the model being trained may learn to satisfy the judge's preferences for length or formatting instead of answering better.

G-Zero does not ask a third model to rank the answers. It asks: after seeing a hint, would the Generator still be as likely to continue the answer it originally wrote? The change does not establish an improvement in quality, but it suggests which questions may be worth answering again. “Zero data” means no external task training set or human preference labels for this post-training, not training from scratch or evaluation without an external judge.

**Core idea: use Hint-$\delta$ to steer the Proposer toward question–hint pairs that influence the current Generator, then use assisted responses as pseudo-preference targets to train the Generator on the question alone.**

## Method

### Overall Architecture
Each round first freezes the Generator while the Proposer writes questions and hints. Hint-$\delta$ measures the effect of the hint on the original answer and informs Proposer optimization. The Proposer is then frozen; the Generator samples assisted and unassisted responses to newly sampled questions, followed by preference-pair filtering and length-normalized DPO. The updated Generator provides feedback in the next round and can answer independently at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sample questions and hints<br/>Freeze the Generator"] --> B["Hint-δ<br/>Score the same answer twice"]
    B --> C["Proposer Optimization<br/>Subtract penalties and apply GRPO"]
    C --> D["Freeze the Proposer<br/>Sample assisted and unassisted answers"]
    D --> E["Preference-Pair Filtering<br/>Recompute Hint-δ and screen pairs"]
    E --> F["Length-Normalized DPO<br/>Train on the question alone"]
    F -->|Next round| A
    F -->|Inference| G["Generator answers independently"]
```

### Key Designs

**1. Hint-$\delta$: score the same unassisted answer twice**

For a question $q$, the Generator first samples an unassisted answer $a_{\text{hard}}=(a_1,\ldots,a_T)$. It holds that token sequence and all answer prefixes fixed while scoring it with the question alone and again with hint $h$. Equation (3) subtracts the hinted score from the unhinted score:

$$
\delta(q,h,a_{\text{hard}})=\frac{1}{T}\sum_{t=1}^{T}\bigl[\log\pi_G(a_t\mid q,a_{<t})-\log\pi_G(a_t\mid q,h,a_{<t})\bigr].
$$

A positive value means the hint makes the original answer less likely. It neither verifies that another answer is better nor compares likelihoods or distances between two answers. For complete sequences sampled under $\pi_G(\cdot\mid q)$, only the expectation of the unnormalized log ratio corresponds to the KL in that direction; the actual statistic is a per-token mean on one sample. Averaging removes the direct benefit of summing over more tokens, not all statistical dependence on length: on the 1,824 raw Round 1 samples, Spearman correlation with unassisted response character count was $-0.41$.

**2. Proposer Optimization: separate likelihood shift from hint length and question repetition**

With the Generator frozen, the reward subtracts two penalties from Hint-$\delta$. The length penalty charges 0.03 per 100 characters above 200 characters, a linear charge rather than a hard cap. Questions in the step are clustered with average linkage using sentence-BLEU at threshold 0.5; each question loses the fraction of the batch in its cluster. This penalizes textual overlap rather than detecting semantic equivalence. Invalid formatting skips $\delta$, incurs a fixed $-1$ penalty, and still incurs the duplication penalty. GRPO uses within-group standardized rewards as relative advantages, with no separate KL term in the experimental objective.

**3. Preference-Pair Filtering: retain lower $\delta$ values within the explored pool**

Once the Proposer is frozen, the Generator samples an unassisted and an assisted answer for each question. Filtering still computes Equation (3) on the newly sampled unassisted answer and retains the lower half of the round's empirical distribution, without excluding near-zero scores separately. The Proposer seeks hints that change the original answer trajectory; preference training need not select the most disruptive examples. The authors hypothesize that lower-$\delta$ pairs may teach subtler structural changes and that higher-$\delta$ pairs are more prone to answer leakage. The score itself neither verifies that account nor measures how far the assisted answer is from the reference policy.

Additional checks require a 100–10,000-character assisted answer and an assisted-to-unassisted character-count ratio of at most 2.5. They discard candidates with a zlib compression ratio below 0.15, a prefix of at least 30 characters shared with the question, or raw role markers.

**4. Length-Normalized DPO: keep the hint in sampling, not in the training input**

For retained pairs, the assisted answer is labeled chosen and the unassisted answer rejected. Both were sampled from the same Generator, and the preference direction is a rule-based pseudo-label. DPO conditions on the original question $q$ for both answers, using the frozen start-of-round Generator as the reference. Equation (6) divides each answer's sequence log-likelihood ratio against the reference by its own token count, then applies the standard DPO logistic loss to favor the chosen score over the rejected score. This reduces the built-in advantage of summing over more tokens but need not eliminate length bias.

### A Worked Example
Appendix F, Figure 5, shows a writing example. The unassisted answer follows a generic template; the assisted one opens with an anecdote or statistic, frames spending as investment, and gives measurable outcomes. The method first measures how the hint changes the likelihood of the generic answer. If the pair passes filtering, the two answers form a preference pair conditioned only on the question. The figure illustrates sampled answers, not a separate test that the updated model reproduces those three details without the hint on that question.

### Loss & Training
**Experimental configuration (Appendix C):** LoRA rank 32. Proposer GRPO uses batch size 128, group size 16, learning rate $4\times10^{-5}$, and 6 steps per round, with a target of 2,000 questions per round. The Generator samples at temperature 0.7; DPO uses $\beta=2.0$, learning rate $1\times10^{-5}$, batch size 8, and up to 50 steps.

**Theoretical scope (§3.4 and Appendix D):** Theorem 1 analyzes idealized standard DPO, not the length-normalized DPO used in experiments. It assumes bounded features and a linear true reward, Bradley–Terry clean preferences, and exact regularized standard-DPO optimization on cumulative retained data in a Gibbs policy class with a fixed reference. Retained data must cover the target question distribution (mismatch factor $C_Q$) and relevant feature directions ($\alpha_{\rm S}$), with bounded self-normalized pseudo-label score noise ($\eta_\delta$). Neither the BLEU penalty nor the lower-half cutoff automatically establishes these conditions.

Under those assumptions, with high probability some iterate $t_0\le T$ is within $\widetilde O(\varepsilon+\kappa_{\rm BT}^{-1}\sqrt{\eta_\delta})$ of the optimal objective on the target distribution, where the objective is expected true reward minus KL to the reference. The retained sample complexity is $\widetilde O(C_Q d^2/(\alpha_{\rm S}^2\kappa_{\rm BT}^2\varepsilon^2))$, where $d$ is feature dimension and $\kappa_{\rm BT}$ is a lower bound on preference-model curvature. This is a best-iterate guarantee, not a proof of monotonic improvement or long-run stability for the tested system.

## Key Experimental Results

### Main Results
Paper Table 1. AIME 24/25 report mean@32 accuracy from 32 independent responses per question at temperature 0.7, not pass@32. IFEval uses greedy decoding: p/i denote prompt/instruction level, and S/L denote strict/loose scoring. AlpLC is the AlpacaEval 2.0 length-controlled win rate against GPT-4-Turbo judged by Qwen3-235B-A22B-Instruct-2507; this judge is for evaluation, not training. All entries are percentages.

| Model Family | Method / Checkpoint | AlpLC (%) | IF-pS (%) | IF-pL (%) | IF-iS (%) | IF-iL (%) | AIME24 (%) | AIME25 (%) | 7-Metric Avg. (%) |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B-Base** | Initial model | 8.94 | 43.07 | 50.28 | 56.00 | 61.75 | 10.42 | 7.19 | 33.95 |
| | R-Zero | 8.04 | 37.56 | 42.79 | 54.12 | 57.37 | 14.92 | 13.34 | 32.59 |
| | G-Zero (Round 1) | 9.07 | 42.33 | 50.83 | 56.24 | 62.71 | 12.19 | 11.36 | 34.96 |
| | G-Zero (Round 2) | 8.47 | 43.81 | 50.83 | 57.92 | 63.43 | 11.15 | 12.40 | 35.43 |
| **Llama-3.1-8B-Instruct** | Initial model | 24.12 | 58.41 | 65.80 | 69.42 | 75.30 | 5.94 | 0.42 | 42.77 |
| | R-Zero | 21.74 | 56.94 | 62.47 | 66.74 | 72.93 | 5.07 | 0.34 | 40.89 |
| | G-Zero (Round 1) | 23.88 | 58.59 | 66.35 | 69.78 | 75.54 | 6.35 | 1.04 | 43.08 |
| | G-Zero (Round 2) | 27.86 | 59.52 | 66.35 | 70.38 | 75.78 | 6.77 | 0.63 | 43.90 |

### Ablation Study
Paper Table 3 compares $\delta$ retention bands only on Round 1 of Qwen3-8B-Base. The full band drops the $\delta$ cutoff, not all screening. The overall average is across the seven underlying metrics, not an equally weighted average of the three domain columns.

| $\delta$ Percentile Band | Chat (AlpLC, %) | IFEval (4-Metric Avg., %) | Math (2-Metric Avg., %) | 7-Metric Avg. (%) |
|---|---|---|---|---|
| Initial model | 8.94 | 52.78 | 8.81 | 33.95 |
| $[0,50]$ (default) | 9.07 | 53.03 | 11.78 | 34.96 |
| $[20,80]$ | 9.07 | 51.82 | 12.54 | 34.40 |
| $[50,100]$ | 9.68 | 51.97 | 10.37 | 34.04 |
| $[0,100]$ | 9.10 | 53.08 | 10.58 | 34.65 |

### Key Findings
- **A higher average does not mean every metric rises.** Against the initial model, Qwen Round 2 gains 5.21 percentage points on AIME25 but loses 0.47 points on AlpLC; R-Zero beats both G-Zero rounds on both AIME sets for this model. Llama Round 2 improves all seven metrics against its initial model, including 3.74 points on AlpLC, but its AIME25 score falls from 1.04% in Round 1 to 0.63% in Round 2.
- **The default filter has the highest average only within this comparison.** The middle band scores best on math and the upper half on chat; the full band scores slightly higher on IFEval than the default but 1.20 percentage points lower on math. These outcomes are consistent with the authors' answer-leakage hypothesis, but leakage was not measured directly and the bands retain different shares of candidates.
- **Transfer and co-evolution are interpretations, not causal findings.** In Table 2, math and code together account for 18.6% of Qwen's retained Round 1 pool. Mean $\delta$ for writing (0.060) and explanation (0.058) exceeds math (0.045); this does not rule out the contribution of math samples to AIME gains. Figure 4 shows a rightward shift in the Round 2 median $\delta$, not that hint quality keeps improving.

## Highlights & Insights
- **Training signal and evaluation criteria are separate:** Contrasting outputs from the same Generator under two contexts yields training pairs without first defining a good open-ended answer. Independent evaluation is still needed because a likelihood shift does not establish the true preference.
- **Exploration and learning need not use the same ranking:** Higher $\delta$ guides the Proposer's search, while lower $\delta$ keeps the Generator from training only on the biggest shifts. Table 3 supports this choice for the tested setup, not universal optimality of the lower half.

## Limitations & Future Work
- **Round 3 failure:** The exploratory third round on Llama-3.1-8B-Instruct discarded all 1,994 candidates because the assisted responses were too short. The authors hypothesize that the Proposer was finding hints that moved likelihood without useful guidance and that length-normalized DPO compounded the shortening; their individual causal contributions were not isolated.
- **Single runs:** The main table has no across-seed error bars. AIME 24/25 have only 30 distinct problems each; drawing more responses per problem cannot substitute for more problems, so small gaps should not be overread.
- **Intrinsic likelihood does not measure safety:** The absence of human labels does not imply value alignment. The authors suggest separate safety evaluation or human checkpoints, neither of which is tested here.

## Related Work & Insights
- **vs R-Zero [Huang et al., 2025]**: R-Zero uses majority voting across multiple rollouts for closed-domain tasks with comparable answers; G-Zero contrasts prompted conditions for the same question to construct its training signal.
- **vs LLM-as-a-Judge [Gu et al., 2024]**: G-Zero does not build its training reward from judge ratings, but its internal proxy can still be gamed and open-ended evaluations may still use a judge.
- **vs NOVER [Liu et al., 2025] / RLPR [Yu et al., 2025]**: These works study verifier-free signals from the generation process; G-Zero actively proposes questions and hints and trains preferences on answers sampled from the same model.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating Hint-$\delta$ as an intrinsic cognitive shift reward to eliminate external judges in open-ended generation is highly original.
- Experimental Thoroughness: ⭐⭐⭐⭐ Validated across base and instruct models from multiple families with insightful ablations, though multi-round stability beyond Round 2 requires further refinement.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear theoretical convergence proofs, and comprehensive mechanistic analyses.
- Value: ⭐⭐⭐⭐⭐ Offers a pivotal paradigm shift toward truly autonomous, verifier-free model self-evolution in real-world open-ended domains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] R-Zero: Self-Evolving Reasoning LLM from Zero Data](../../ICLR2026/reinforcement_learning/r-zero_self-evolving_reasoning_llm_from_zero_data.md)
- [\[ICLR 2026\] LongWriter-Zero: Mastering Ultra-Long Text Generation via Reinforcement Learning](../../ICLR2026/reinforcement_learning/longwriter-zero_mastering_ultra-long_text_generation_via_reinforcement_learning.md)
- [\[ICLR 2026\] From Verifiable Dot to Reward Chain: Harnessing Verifiable Reference-based Rewards for RL of Open-ended Generation](../../ICLR2026/reinforcement_learning/from_verifiable_dot_to_reward_chain_harnessing_verifiable_reference-based_reward.md)
- [\[NeurIPS 2026\] Toward Online Robust Zero-Sum Markov Games with Function Approximation](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/toward_online_robust_zero-sum_markov_games_with_function_approximation/)
- [\[NeurIPS 2026\] GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/gae_falls_short_in_imperfect_information_self_play_reinforcement_learning/)

</div>

<!-- RELATED:END -->
