---
title: >-
  [Paper Note] LLM-as-a-Verifier: A General-Purpose Verification Framework
description: >-
  [ICLR 2027][LLM Evaluation][Verification Scaling] A training-free probabilistic verification framework that computes continuous rewards from scoring-token logits, scales verification along granularity, repetition, and criteria decomposition, and ranks trajectories via Probabilistic Pivot Tournament to achieve SOTA across coding, robotics, and medical benchmarks.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Verification Scaling
  - Probabilistic Pivot Tournament
  - Dense Reward Modeling
date: 2026-12-19
content_hash: a33ec0d4dfe75652
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/) for clean math rendering, diagrams, and cross-venue search.

# LLM-as-a-Verifier: A General-Purpose Verification Framework

**Conference**: ICLR 2027  
**arXiv**: [2607.05391](https://arxiv.org/abs/2607.05391)  
**OpenReview**: [https://openreview.net/forum?id=XkPHo8tXiS](https://openreview.net/forum?id=XkPHo8tXiS)  
**Area**: LLM Evaluation  
**Keywords**: LLM verification, scoring-token expectation, verification scaling, Probabilistic Pivot Tournament, dense reward signal  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/](https://en.papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/)  

## TL;DR
This paper introduces **LLM-as-a-Verifier**, a training-free general-purpose verification framework that derives continuous rewards from the expectation over scoring-token logits, scales verification along score granularity, repeated evaluation, and criteria decomposition, and selects solutions in $\mathcal{O}(Nk)$ comparisons via Probabilistic Pivot Tournament (PPT), achieving SOTA on Terminal-Bench V2 (86.5%), SWE-Bench Verified (78.2%), RoboRewardBench (87.4%), and MedAgentBench (73.3%).

## Background & Motivation
Scaling pretraining, post-training, and test-time compute has driven rapid gains in large language model (LLM) generation, yet verification—determining whether a candidate solution or agent trajectory is actually correct—has not scaled at the same pace. On complex agentic tasks, frontier models already produce a valid solution when sampled repeatedly: pooling trajectories across the Terminal-Bench V2 leaderboard yields an oracle Pass@$K$ of 98.9%. Standard LLM-as-a-Judge methods fail to capture this headroom because they prompt a model to output a single discrete score token (e.g., 1 to 5), collapsing the underlying scoring distribution into one argmax integer and causing frequent ties (26.7% at $K=1$ on Terminal-Bench) when comparing nuanced solutions.

Trained reward models such as process reward models (PRMs), outcome reward models (ORMs), or specialized robotics reward models (e.g., RoboReward and Robometer) avoid discrete ties, but they depend heavily on curated domain-specific supervision and generalize poorly across heterogeneous modalities like shell execution, multi-frame manipulation video, and clinical tool use. This creates a central tension: test-time best-of-$N$ selection, online progress monitoring, and reinforcement learning (RL) credit assignment all require fine-grained, calibrated, cross-domain continuous feedback, whereas discrete judges are too coarse and trained reward models are too narrow.

The authors distinguish a *judge* (which emits a coarse overall decision) from a *verifier* (which confirms correctness with fine-grained calibration), recognizing that an LLM's own scoring-token logits already encode graded uncertainty without any additional training. **Core idea: treat verification as an independent scaling axis by taking the expectation over the full scoring-token logit distribution to produce continuous rewards, scaling accuracy along granularity, repeated evaluation, and criteria decomposition, and pairing these scores with a ring-seeded Probabilistic Pivot Tournament (PPT) for cost-efficient trajectory ranking, progress tracking, and dense RL rewards.**

## Method

### Overall Architecture
LLM-as-a-Verifier is a training-free, plug-and-play verification pipeline applicable across text, code, and multi-frame video trajectories. Given a task prompt and $N$ candidate trajectories from a generation policy, the framework scores trajectory pairs by extracting scoring-token logprobs, averaging their continuous expectations across granularity levels, repetitions, and decomposed criteria, and converting score gaps into Bradley–Terry preference probabilities. Probabilistic Pivot Tournament (PPT) then aggregates these soft preferences in $\mathcal{O}(Nk)$ comparisons to select the winning trajectory, while the same continuous prefix or trajectory scores double as a real-time progress proxy and a drop-in dense reward for off-policy and on-policy RL.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Prompt + N Candidate Trajectories<br/>Code / Video / Clinical EHR"] --> B["Scoring-Token Expectation<br/>Continuous Reward from Full Logits"]
    B --> C["Three-Axis Verification Scaling<br/>Granularity G × Repetitions K × Criteria C"]
    C -->|Bradley-Terry Preference| D["Probabilistic Pivot Tournament<br/>Ring Pass → Top-k Pivots → Pivot Rounds"]
    D --> E["Best Trajectory Selection<br/>Test-Time Scaling / Ranking"]
    C -.->|Prefix / Trajectory Scores| F["Progress Monitoring & Dense RL Rewards<br/>VOC Tracking / DSRL-SAC / GRPO"]
```

### Key Designs

**1. Scoring-Token Expectation: Replacing Discrete Argmax Scores with Full Logit Expectations to Eliminate Ties**

Standard LLM judges collapse nuanced reasoning into a single highest-probability integer token, so even when the verifier's chain-of-thought spots a subtle flaw in one trajectory, both candidates often round to the same discrete rating. LLM-as-a-Verifier prompts the model with a pairwise rubric and extracts the conditional token probability distribution at the `<score_A>` and `<score_B>` positions over an ordered score vocabulary $V_{\text{score}}=\{v_1,\dots,v_G\}$. To support high granularity in a single token position without multi-token digit splitting, the framework uses a letter-based scale mapped to scalar values $\phi(v_g)$, and computes the continuous expected reward averaged across $C$ criteria and $K$ independent evaluations:

$$
R(x,\tau)=\frac{1}{CK}\sum_{c=1}^{C}\sum_{k=1}^{K}\sum_{g=1}^{G} p_{\theta}(v_g \mid x,c,\tau)\,\phi(v_g)
$$

After linear normalization onto $[0,1]$, pairwise score differences are converted into soft win probabilities via the Bradley–Terry model, $P(\tau_i \succ \tau_j \mid x) = \sigma(R(x,\tau_i)-R(x,\tau_j))$. For closed frontier APIs that do not expose token logprobs (such as GPT-5.5), the authors introduce a two-stage workaround: the closed model generates a free-form reasoning trace comparing the two trajectories, and an open-logprob verifier (Gemini 2.5 Flash, $G=20$) ingests the task, trajectories, and reasoning to emit the continuous logit expectation, recovering calibrated zero-tie scores without sacrificing frontier reasoning quality.

**2. Three-Axis Verification Scaling: Orthogonally Reducing Quantization, Variance, and Rubric Bias**

A single forward pass under one holistic prompt suffers from three distinct error sources, which the framework targets through three complementary knobs in the expectation formula. First, scaling **score granularity $G$** does not add external knowledge, but gives the decoder a finer projection space for its internal belief, improving the signal-to-noise ratio (SNR) between correct ($s_c$) and incorrect ($s_i$) trajectory scores:

$$
\mathrm{SNR}(G)=\frac{\mathbb{E}[s_c - s_i]}{\sqrt{\mathrm{Var}(s_c - s_i)}}
$$

On Terminal-Bench V2, increasing $G$ from 1 to 20 lifts SNR from 0.775 to 0.799 and pairwise accuracy from 73.1% to 77.5%. Second, scaling **repeated evaluation $K$** acts as a Monte Carlo average whose sampling variance decays as $\mathcal{O}(1/K)$, raising accuracy from 74.7% ($K=1$) to 77.5% ($K=16$) before hitting diminishing returns from systematic example bias. Third, **criteria decomposition $C$** breaks compound judgments ("is this trajectory correct?") into independent sub-rubrics—for coding agents, Specification (task requirements), Output (format compliance), and Errors (absence of failure signals in logs/tool outputs)—preventing the verifier from fixating on a single salient cue and pushing accuracy from 75.2%–76.4% (single criterion) to 78.3% when ensembled.

**3. Probabilistic Pivot Tournament (PPT): Debiased $\mathcal{O}(Nk)$ Candidate Selection Under Tight Budgets**

Full round-robin pairwise comparison over $N$ trajectories requires $\binom{N}{2}=\mathcal{O}(N^2)$ verifier calls, which becomes prohibitive as candidate pools grow, whereas comparing against random anchors wastes budget on weak rollouts. PPT runs in three stages. First, the **ring pass** samples a uniformly random Hamiltonian cycle over the $N$ candidates and evaluates only the $N$ adjacent pairs; because every trajectory appears exactly once in slot A and once in slot B, positional bias cancels out in expectation.

Second, **pivot selection** ranks all candidates by their ring-pass mean preference $w_i/c_i$ and selects the top-$k$ empirical leaders as the pivot set $\mathcal{P}$. Third, **pivot rounds** evaluate every non-pivot-vs-pivot pair and every intra-pivot pair (excluding pairs already scored on the ring), accumulating Bradley–Terry soft wins $w_i$ and comparison counts $c_i$ across all stages and returning $\arg\max_i w_i/c_i$. Dividing by $c_i$ corrects for pivots participating in more matches, and the total comparison count $N + k(N-k) + \binom{k}{2} = \mathcal{O}(Nk)$ focuses verification compute on separating the strongest contenders.

**4. Progress Monitoring & Dense RL Rewards: Reusing Continuous Verifier Signals for Safety and Policy Optimization**

Because the expected reward tracks incremental completion smoothly rather than saturating at binary extremes, the paper extends it to two downstream applications. For **online progress monitoring**, scoring trajectory prefixes $\tau_{1:t}$ yields a scalar progress curve evaluated by Value-Order Correlation (VOC), the Spearman rank correlation between chronological step index and verifier score. Successful runs climb nearly monotonically while stalled or failing runs stay flat, enabling **TurboAgent**, an inference-time proxy extension for Claude Code and OpenAI-API compatible clients that runs parallel PPT selection and visualizes live progress without modifying the underlying harness.

For **dense RL rewards**, off-policy fine-tuning of a $\pi_0$ vision-language-action policy with DSRL-SAC queries a VLM verifier on uniformly subsampled rollout frames to compute prefix progress $\rho_t = R(x,\tau_{1:t})$ and relabels replay-buffer transitions via $r_t = r_t^{\text{env}} + \lambda \rho_t$ without altering the SAC objective. In on-policy GRPO fine-tuning of Qwen3-8B on MATH, early training groups frequently contain all-incorrect final answers whose group-relative advantages vanish; running PPT over the group's reasoning traces injects a standardized preference score via $r_i = r_{\text{correct},i} + r_{\text{format},i} + \beta r_{\text{reasoning},i}$, preserving informative gradients even when final answers tie at zero.

### A Worked Example
On Terminal-Bench V2's `query-optimize` task (Claude Opus 4.5 under OpenHands, verified by Gemini 2.5 Flash over 100 trials), both trajectories output a faster SQL query, but the correct rollout waits 5m03s for the original query to finish on the canonical unindexed SQLite database and diffs the outputs directly, whereas the failing rollout aborts twice, copies the database, adds indexes to the copy to generate a reference output, and deletes all verification artifacts. Although the verifier's reasoning trace consistently catches this methodological flaw in hedged wording, a discrete 1–5 judge collapses the nuance into **88/100 ties** and only 12/100 correct rankings. Taking the continuous expectation over the same $G=5$ scale eliminates ties completely (**0/100**) and raises correct rankings to 69/100, while scaling granularity to $G=20$ further sharpens separation to **77/100** with zero ties.

## Key Experimental Results

### Main Results
Evaluated zero-shot as a trajectory reward model (default $G=20$, $K=8$, and 3-criterion decomposition unless noted), LLM-as-a-Verifier sets new state-of-the-art results across coding, medical, and robotics benchmarks without domain-specific training:

| Benchmark | Candidate Pool & Verifier Setup | Pass@1 | Strongest Baseline | Oracle Pass@$N$ | Ours (LLM-as-a-Verifier) |
|-----------|---------------------------------|--------|--------------------|-----------------|--------------------------|
| Terminal-Bench V2 | GPT-5.5 (Capy, $N=5$), Gemini 2.5 Flash | 83.1% | GPT-5.5 + NexAU-AHE (84.7%) | 92.1% | **86.5%** |
| SWE-Bench Verified | Opus 4.5 + G3 Flash + M2.5 (heterogeneous $N=3$), Gemini 2.5 Flash | 76.1% | Claude Opus 4.5 (76.8%) | 84.4% | **78.2%** |
| MedAgentBench | Claude Opus 4.8 (AgentBench, $N=5$), Gemini 2.5 Flash | 70.2% | Claude Opus 4.8 (70.2%) | 75.0% | **73.3%** |
| RoboRewardBench (500 pairs) | Zero-shot Qwen 3.6 35B ($G=20, K=8$) | — | RoboReward-8B (81.4%) | — | **87.4%** |

Across auxiliary evaluations, combining continuous expectation rewards ($K=8$) with RoboReward-8B reduces Mean Absolute Error against human labels on RoboRewardBench from 1.11 to **0.72**. For progress estimation on 500 robotics trajectories, LLM-as-a-Verifier (Qwen 3.6 35B, $K=5, G=20$) attains a Spearman VOC of **0.966**, far surpassing RoboReward-8B (0.877), Robometer-4B (0.780), and TOPReward (0.565). In reinforcement learning, dense verifier rewards deliver **$\approx 1.8\times$** higher sample efficiency and a higher final success rate (**0.76** vs. 0.69) for DSRL-SAC on LIBERO-90 ketchup, and **$\approx 1.1\times$** sample efficiency for GRPO on MATH.

### Ablation Study
The table below summarizes the ranking budget–accuracy trade-off on Terminal-Bench V2 ($N=20$ candidates per task across 89 tasks under Terminus-2) and the two-stage closed-model workaround (GPT-5.5 $\to$ Gemini 2.5 Flash) versus discrete scoring:

| Experiment | Config | Pairs / Budget | Accuracy (%) | Tie Rate (%) | Note |
|------------|--------|----------------|--------------|--------------|------|
| Ranking ($N=20$) | pass@1 | — | 52.64 | — | single-trajectory baseline |
| Ranking ($N=20$) | V1 ($5N$ budget) | 7,000 | 65.85 | — | best V1 point ($7N$ drops to 65.53%) |
| Ranking ($N=20$) | PPT ($k=3$) | 4,723 | 66.17 | — | beats all V1 budgets with 3 pivots |
| Ranking ($N=20$) | PPT ($k=5$) | 6,609 | 66.27 | — | lower budget and higher accuracy than V1 ($5N$) |
| Ranking ($N=20$) | PPT ($k=9$) | 9,630 | 67.13 | — | nears round-robin with 26.5% fewer pairs |
| Ranking ($N=20$) | Full Round-Robin | 13,111 | 67.42 | — | $\mathcal{O}(N^2)$ upper bound |
| Closed-API ($K=1$) | GPT-5.5 (Discrete 1–10) | $K=1$ | 74.9 | 10.9 | coarse integer scores cause frequent ties |
| Closed-API ($K=1$) | GPT-5.5 $\to$ Gemini 2.5 Flash | $K=1$ | **80.1** | **0.0** | +5.2 pts gain at $K=1$ with zero ties |
| Closed-API ($K=16$) | GPT-5.5 (Discrete 1–10) | $K=16$ | 79.1 | 5.0 | heavy ensembling still trails continuous $K=1$ |
| Closed-API ($K=16$) | GPT-5.5 $\to$ Gemini 2.5 Flash | $K=16$ | **81.2** | **0.0** | consistent lead and zero ties |

### Key Findings
- **Single-pass continuous verification matches or beats heavily ensembled discrete judges**: On Terminal-Bench V2, a discrete judge incurs a 26.7% tie rate at $K=1$ and still leaves 5.5% ties at $K=16$, only matching a $K=1$ continuous verifier; in the closed-API experiment, continuous $K=1$ (80.1%) outperforms discrete $K=16$ (79.1%).
- **All three scaling axes contribute additively with clear saturation behavior**: On Terminal-Bench V2, accuracy climbs from 73.1% to 77.5% across $G=1 \to 20$, from 74.7% to 77.5% across $K=1 \to 16$, and to 78.3% with three-criterion ensembling; on RoboRewardBench, scaling $K=1 \to 8$ improves preference accuracy from 81.5% to 87.4% before saturating at the noise floor.
- **Strong transfer across agent harnesses and heterogeneous model pools**: Applying the exact same Gemini 2.5 Flash verifier to Terminus-Kira (Opus 4.6) and Terminus-2 (GPT-5.3-Codex) on Terminal-Bench V2 yields 79.4% (~+5 pts over baselines) and 71.2% (+2.7 pts over Gemini 3.1 Pro, +8.3 pts over Opus 4.6), while SWE-Bench Verified shows effective selection across distinct model families.
- **Effective as both a PRM and an ORM**: Used as a per-step PRM, scaling sampled actions per step $k=1 \to 9$ monotonically lifts pass@1 on TauBench (48.7% $\to$ 55.7%) and Terminal-Bench (49.8% $\to$ 54.3%) at $3\times$ lower compute than V1; as a Best-of-$N$ ORM, it improves pass@1 over base models by +9.5% on SWE-Bench Lite, +18.5% on AIME, and +21.3% on HMMT.

## Highlights & Insights
- **Letter-based scoring scales unlock single-token logprob extraction at high granularity**: Because multi-digit numbers (10–20) split into multiple tokens in most tokenizers, mapping score levels to single-token letters is a minimal, zero-cost engineering trick that makes fine-grained expectation computation practical.
- **Pinpointing distribution collapse as the root failure mode of LLM judges**: Through SNR decomposition and the `query-optimize` trace analysis, the paper shows that discrete judges fail not because the model misses errors, but because argmax discretization erases calibrated confidence margins—an insight directly applicable to automated evaluation and preference labeling pipelines.
- **Hamiltonian ring debiasing plus top-$k$ pivot tournaments is broadly transferable**: PPT uses just $N$ ring comparisons to simultaneously cancel A/B slot bias and identify strong anchors, concentrating the remaining $\mathcal{O}(Nk)$ budget on top contenders; this algorithm transfers cleanly to any large-pool pairwise reranking or RLHF preference curation task.
- **One training-free continuous signal spans selection, monitoring, and RL**: Rather than training separate reward models for test-time search, runtime safety monitoring, and policy optimization, calibrated logit expectations exhibit natural temporal monotonicity (0.848 VOC on successful code runs, 0.966 on robotics) that serves all three roles.

## Limitations & Future Work
- **Dependence on token-level logprob access**: Many proprietary frontier APIs withhold logprobs; while the two-stage closed-reasoning-to-open-scorer workaround recovers most of the gain, it adds an extra inference hop, latency, and orchestration overhead.
- **Hand-crafted criteria decomposition and fixed repetition budgets**: Current sub-criteria (Specification, Output, Errors) are manually specified per domain, and $K$ is allocated uniformly across examples; learning or dynamically generating task-specific rubrics and allocating repetitions adaptively based on verifier entropy remain open directions.
- **RL evaluation is limited to single-turn or episodic relabeling**: Experiments cover single-turn math completions (GRPO) and post-rollout frame relabeling (DSRL-SAC), leaving multi-turn agentic RL—with per-step online verifier rewards and potential reward-hacking dynamics—for future work.
- **Wall-clock latency and token cost on very long trajectories**: Even with $\mathcal{O}(Nk)$ comparisons, multiplying long multi-turn code logs or dense video frames by $K=8$ repetitions and $C=3$ criteria introduces non-trivial inference cost that practitioners must balance against accuracy gains.

## Related Work & Insights
- **vs LLM-as-a-Judge (MT-Bench, G-Eval)**: Prior LLM judges largely target single-turn natural-language responses with coarse discrete ratings or holistic preferences; this work focuses on long-horizon agent trajectories spanning shell execution, robotics video, and clinical EHR workflows, systematically characterizing granularity, repetition, and criteria scaling while eliminating ties.
- **vs Trained Reward Models (ORM / PRM / RoboReward / Robometer)**: Learned reward models require tens of thousands to millions of labeled domain trajectories and struggle out-of-domain; LLM-as-a-Verifier is completely training-free and modality-agnostic, outperforming trained robotics reward models zero-shot on both RoboRewardBench preference accuracy (87.4%) and VOC (0.966).
- **vs Parallel Self-Verification & Binary Probability Rewards (V1 / TOPReward)**: V1 requires higher pairwise budgets ($3N$–$7N$) and plateaus on larger candidate pools, while TOPReward's binary $P(\texttt{True})$ saturates quickly at 1.0 mid-trajectory; taking the expectation over a multi-level scoring distribution avoids saturation, and PPT approaches full round-robin accuracy at far lower cost.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clearly establishes verification as an independent scaling axis and unifies logit-expectation scoring, three-axis scaling, and ring-seeded pivot tournaments into a clean framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across coding, robotics, medicine, and math, covering test-time ranking, PRM/ORM, harness transfer, VOC monitoring, closed-API workarounds, and off/on-policy RL.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp presentation with illuminating qualitative case studies (`query-optimize`, `pytorch-model-cli`) and tight alignment between equations, figures, and experiments.
- Value: ⭐⭐⭐⭐⭐ Training-free, drop-in, and already demonstrated via TurboAgent for live coding agents and dense RL shaping—high practical impact for agent evaluation and test-time scaling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ACL 2025\] skLEP: A Slovak General Language Understanding Benchmark](../../ACL2025/llm_evaluation/sklep_a_slovak_general_language_understanding_benchmark.md)
- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)
- [\[ICLR 2027\] Dataset Signatures in Human-LLM Interactions and User Modeling](dataset_signatures_in_human-llm_interactions_and_user_modeling.md)
- [\[ICLR 2027\] Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges](calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges.md)

</div>

<!-- RELATED:END -->
