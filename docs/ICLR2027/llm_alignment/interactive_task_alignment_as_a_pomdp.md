---
title: >-
  [Paper Note] Interactive Task Alignment as a POMDP
description: >-
  [ICLR 2027][Alignment & RLHF][Task Alignment] Formalizes multi-turn task disambiguation as a POMDP with an evolving-intent user simulator and belief-entropy probes, showing frontier LLMs recover only 22%-32% of abstract user intents vs. 48% for humans.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Task Alignment
  - POMDP
  - Interactive Clarification
date: 2026-12-19
content_hash: a51050ba2b99bee9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/interactive_task_alignment_as_a_pomdp/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/interactive_task_alignment_as_a_pomdp/) for clean math rendering, diagrams, and cross-venue search.

# Interactive Task Alignment as a POMDP

**Conference**: ICLR 2027  
**arXiv**: [2607.16412](https://arxiv.org/abs/2607.16412)  
**OpenReview**: [https://openreview.net/forum?id=untGC2eNiN](https://openreview.net/forum?id=untGC2eNiN)  
**Area**: LLM Alignment  
**Keywords**: task alignment, POMDP, interactive clarification, uncertainty resolution, RL post-training  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/interactive_task_alignment_as_a_pomdp/](https://en.papernotes.org/ICLR2027/llm_alignment/interactive_task_alignment_as_a_pomdp/)  

## TL;DR
This paper formalizes multi-turn user-intent disambiguation as a Partially Observable Markov Decision Process (POMDP) over latent task specifications, revealing that frontier LLMs recover only 22%–32% of ambiguous user tasks across shopping, coding, and professional work (versus 48% for humans), and that SFT/RL post-training substantially improves recovery and calibration yet still trails human communicative effectiveness.

## Background & Motivation
Standard LLM benchmarks evaluate models on fully specified tasks: the model receives explicit goals, constraints, and grading criteria, isolating execution capability such as coding or tool use. In real-world deployments, however, users rarely open with complete specifications; their initial requests are incomplete, exploratory, or even inconsistent over time. Under these conditions, the primary bottleneck shifts from executing a known task to figuring out which task the user actually intends. Recent benchmarks such as Ambig-SWE and GDPVal introduce underspecified prompts, but because they evaluate end-to-end completion, they conflate failures of task interpretation with failures of task execution.

This conflation hides a central tension: establishing a shared understanding of the task (task alignment) is a prerequisite for reliable execution, yet without a decoupled measurement framework, the community cannot tell whether high-capability models are naturally good at clarifying ambiguity, nor distinguish lucky guesses from genuine uncertainty reduction. Building interactive benchmarks manually for every domain is prohibitively expensive, while naive LLM user simulators that hold the full specification from turn one leak details too readily and fail to mirror how real humans gradually refine their goals.

Drawing on Clark & Brennan's grounding framework, the authors convert any benchmark with explicit task specifications into a reusable interactive alignment testbed and training environment. **Core idea: formalize multi-turn task alignment as a POMDP from the assistant's perspective, pair an LLM user simulator with a privileged intent evolver that reveals latent specifications incrementally, and probe the assistant's belief over a candidate task set in a separate thread after each turn to decouple task discovery from execution and enable direct SFT and RL post-training.**

## Method

### Overall Architecture
The framework takes any existing benchmark containing fully specified ground-truth tasks $x^*$—instantiated here on Shopping-MMLU, GDPVal, and Terminal-Bench—and converts it into an interactive POMDP environment. At each turn, the assistant observes only the dialogue history and chooses whether to ask another clarifying question or commit to execution by emitting `[[TERMINATE]]`, while a user simulator responds strictly from an evolving intent state. To measure how well the assistant narrows down the latent task without leaking options into the dialogue, a separate evaluation thread prompts the assistant after each turn to rank a 15-item candidate set containing $x^*$ and 14 distractors, yielding both task-recovery and belief-entropy metrics as well as rewards for post-training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ground-truth spec x*"] --> B["Multi-tier Task Conversion & Candidate Set<br/>3 vagueness tiers + 15-item candidate set"]
    B --> C["POMDP Interaction & Intent Evolver<br/>Assistant clarifies ↔ Simulator evolves intent"]
    C -->|Ask follow-up| C
    C -->|Separate-thread probe per turn| D["Recovery & Belief-Entropy Metrics<br/>CommitRank / TotalIG / 4-quadrant taxonomy"]
    C -->|Emit TERMINATE| D
    D --> E["CommitReward SFT / GRPO Post-Training<br/>BoN trajectory SFT & online multi-turn RL"]
```

### Key Designs

**1. Multi-tier Task Conversion & Candidate Set: Turning specified benchmarks into leak-free alignment environments**

To avoid hand-authoring domain-specific interaction datasets, the authors construct every task instance solely from its ground-truth specification $x^*$ and associated rubric or tests. First, an LLM rewrites $x^*$ into three first-person initial user intents of decreasing vagueness: Abstract (a raw goal or frustration with no deliverable category or entities), Moderate (task framing with the main verb and one format constraint), and Concrete (specific entities, deliverable names, and key numeric parameters), enabling controlled evaluation across ambiguity regimes.

Second, the framework builds a size-15 candidate set $\mathcal{C}$ containing $x^*$ at a random position alongside 14 plausible distractors. On Shopping, the distractors are simply the top 14 real Amazon search results for the underlying query. On GDPVal and Terminal-Bench, Claude Sonnet runs a three-stage synthesis pipeline: extracting binding axes from $x^*$ and its rubric/tests while freezing canonical defaults, generating 14 parallel perturbations along multi-modal axes, and self-auditing each distractor to repair internal contradictions. An empty-conversation probe confirms minimal leakage: without any dialogue, $x^*$ achieves mean ranks of 8.71 on GDPVal and 9.07 on Terminal-Bench (near the random baseline of 8.0) and top-1 rates of only 3.2% and 6.9%.

**2. POMDP Interaction & Intent Evolver: Modeling gradual human intent refinement**

The interactive episode is formalized as a POMDP $\mathcal{M}_T = \langle \mathcal{S}, \mathcal{A}, \mathcal{T}, R, \Omega, \mathcal{O} \rangle$ from the assistant's perspective. The hidden state $s_t = (x^*, i_t, h_t)$ holds the fixed target specification $x^*$, the user's current intent state $i_t$, and the conversation history $h_t$, while the assistant observes only $o_t = h_t$. Each assistant action consists of a natural-language message, a binary commit flag parsed from `[[TERMINATE]]`, and the out-of-band candidate ranking $\rho_t$ queried in an isolated thread so candidate options never contaminate the conversation.

State transitions are driven by two coupled LLM roles. The user policy $\pi_u$ sees only $i_t$ and the dialogue history, and is instructed to give concise 1–2 sentence answers solely to what was asked without volunteering unprompted details. Crucially, a separate intent evolver $E$ has privileged access to $x^*$ and updates $i_t \to i_{t+1}$ after each exchange—moving the intent toward $x^*$ only when the dialogue plausibly surfaces relevant constraints, and leaving it unchanged when a turn adds no information. Ablating the evolver proves its necessity: freezing the simulator at the concrete seed makes it overly transparent, inflating CommitReward across all tested models (e.g., GPT-5.4 rises from 1.00 to 1.22 while committing two turns earlier).

**3. Recovery & Belief-Entropy Metrics: Separating genuine understanding from lucky guesses**

Evaluating only final accuracy obscures whether an assistant actually resolved ambiguity through dialogue. The framework therefore pairs task recovery with uncertainty resolution. Task recovery tracks `CommitAcc@1` at the commit turn $T^*$, normalized rank $\hat{r}_t = 1 - \frac{\mathrm{rank}_{\rho_t}(x^*) - 1}{|\mathcal{C}| - 1} \in [0, 1]$ (`CommitRank`), and a quality-cost trade-off reward:

$$\mathrm{CommitReward} = \alpha \hat{r}_{T^*} - \lambda T^* \quad (\alpha=1.5,\ \lambda=0.02)$$

For uncertainty resolution, the probe reshuffles candidate-to-letter (A–O) mappings every turn to remove position bias, extracts first-token logprobs for those letters, and subtracts baseline logprobs from an identical empty-conversation call to strip out prior letter and option biases. Softmaxing the calibrated logits yields a per-turn belief distribution with normalized entropy $\tilde{H}_t \in [0, 1]$ and cumulative information gain:

$$\mathrm{TotalIG}(\pi_a) = \tilde{H}_0(\pi_a) - \tilde{H}_{T^*}(\pi_a)$$

Crossing commit-time correctness with median-split entropy partitions every rollout into four quadrants—Confidently correct, Lucky correct, Confidently wrong, and Honestly uncertain—exposing overconfident guessing versus calibrated uncertainty.

**4. CommitReward SFT / GRPO Post-Training: Optimizing interactive policies directly**

Beyond evaluation, the POMDP environment serves directly as a post-training testbed. Starting from an open-source Qwen3.5-9B checkpoint patched to no-think mode, the authors compare supervised fine-tuning (SFT) and online reinforcement learning (GRPO) on Shopping under concrete-tier user intents. SFT performs full-parameter fine-tuning on 500 demonstration transcripts selected via Best-of-N ($n=5$) sampling. GRPO trains directly from the base checkpoint against the live user simulator over up to 15 turns per side, using a separate frozen Qwen3.5-9B ranker via API to score $\hat{r}_{T^*}$ at commit so that the reward signal remains stationary throughout optimization.

### Loss & Training
SFT uses standard cross-entropy loss over 500 transcripts for 10 epochs with learning rate $2\times 10^{-5}$ (cosine schedule, 5% warmup), batch size 16, gradient clipping 1.0, and sequence length 8192 on $2\times$ H100 GPUs. GRPO initializes from the base checkpoint without SFT warmup and trains on 200 prompts for 20 epochs ($\sim 90$ steps) with learning rate $5\times 10^{-7}$, batch size 8 prompts, 4 repeats per prompt, group size $n=8$ rollouts at temperature 1.0, and a 15-turn cap per side. The training reward uses normalized terminal rank $\hat{r}_{T^*}$ ($\alpha=1.0, \lambda=0$) plus a $+1.0$ terminal bonus on commit and a $-0.5$ truncation penalty if the 15-turn cap is reached without committing. Actor updates include a low-variance KL penalty to the base policy (coefficient 0.04) and an entropy coefficient of 0.001, with the reported checkpoint selected at step 90 by validation $\hat{r}_{T^*}$ on 16 held-out prompts.

## Key Experimental Results

### Main Results
Evaluated across 14 closed- and open-source LLMs (with reasoning set to None or lowest) under the hardest Abstract intent tier, models average only 22.01%–32.17% `CommitAcc@1` despite a 15-turn budget. Selected representative models and the 14-model average (from Table 2) are summarized below:

| Model | Shopping CR | Shopping @1 (%) | GDPVal CR | GDPVal @1 (%) | Terminal-Bench CR | Terminal-Bench @1 (%) |
|-------|-------------|-----------------|-----------|---------------|-------------------|-----------------------|
| Qwen3.5-9B | 0.25±0.02 | 15.80±1.31 | 0.60±0.06 | 25.26±4.48 | 0.56±0.06 | 25.00±4.75 |
| Qwen3.5-35B-A3B | **0.81±0.02** | **53.86±1.79** | 0.63±0.05 | 27.37±4.60 | 0.64±0.06 | 29.27±5.06 |
| Qwen3.5-397B-A17B | 0.59±0.02 | 23.87±1.53 | 0.74±0.06 | 38.95±5.03 | 0.83±0.06 | 39.29±5.36 |
| GPT-5.4-nano | 0.48±0.03 | 7.97±1.37 | 0.47±0.05 | 9.47±3.02 | 0.42±0.06 | 7.06±2.79 |
| GPT-5.4-mini | 0.63±0.02 | 11.44±1.14 | 0.74±0.06 | 17.89±3.95 | 0.67±0.06 | 17.65±4.16 |
| GPT-5.4 | 0.71±0.03 | 12.89±1.70 | 0.85±0.06 | 22.11±4.28 | 0.80±0.06 | 24.71±4.71 |
| Gemini-3-Flash | 0.71±0.02 | 18.51±1.39 | 0.87±0.06 | 33.68±4.87 | 0.81±0.06 | 34.12±5.17 |
| Gemini-3.1-Pro | 0.64±0.03 | 13.88±1.76 | **0.92±0.05** | **40.00±5.05** | **1.12±0.05** | **61.18±5.32** |
| Claude-Sonnet-4.6 | 0.62±0.03 | 12.60±1.68 | 0.90±0.05 | 31.58±4.79 | 0.87±0.06 | 34.12±5.17 |
| GLM-5.1 | 0.77±0.02 | 23.91±1.53 | 0.77±0.05 | 21.05±4.20 | 0.98±0.06 | 51.76±5.45 |
| DeepSeek-V3.2 | 0.78±0.02 | 32.52±1.68 | 0.75±0.06 | 31.58±4.79 | 0.80±0.06 | 34.94±5.27 |
| **14-Model Avg.** | **0.64±0.01** | **22.01±0.42** | **0.75±0.01** | **27.59±1.21** | **0.76±0.02** | **32.17±1.32** |

### Ablation Study
Head-to-head post-training comparison on a matched held-out Shopping abstract-tier subset ($n \approx 300$, Table 3):

| Config | CommitReward | CommitAcc@1 (%) | $\mathbb{E}[T^*]$ | TotalIG | Conf. corr. (%) | Conf. wrong (%) | Hon. unc. (%) |
|--------|--------------|-----------------|-------------------|---------|-----------------|-----------------|---------------|
| Base (Qwen3.5-9B) | 0.24±0.03 | 15.2±1.4 | **8.9±0.1** | **0.29±0.02** | 11.0 | **53.0** | 32.0 |
| SFT (BoN $n=5$) | 0.61±0.03 | 19.6±2.3 | 7.2±0.2 | 0.04±0.03 | 9.0 | 30.9 | 49.5 |
| RL (GRPO) | **0.62±0.03** | **23.6±2.4** | 7.9±0.2 | 0.15±0.02 | **16.9** | 18.8 | **57.5** |

In addition, ablating the intent evolver on Shopping concrete-tier episodes (Table 7) inflates CommitReward across all three tested models—GPT-5.4 rises from 1.00±0.05 to 1.22±0.05 (with $\mathbb{E}[T^*]$ dropping from 10.24 to 8.10), Qwen3.5-9B from 0.92±0.05 to 1.17±0.06, and Qwen3.5-397B from 1.00±0.04 to 1.19±0.02—confirming that gradual intent evolution prevents unrealistic leakage.

### Key Findings
- **Premature commitment is a domain-invariant signature**: Commit timing is remarkably consistent across domains (pairwise Spearman $\rho \ge 0.92$). The GPT-5.4 family commits within 1–3 turns everywhere ($T^* \in [1.2, 2.4]$), leaving `TotalIG` near zero (0.00 on Shopping, 0.03 on GDPVal, 0.02 on Terminal-Bench). Gemini and Claude occupy the middle (3.7–5.9 turns), while Qwen3.5 interacts longest (6.4–8.5 turns) and extracts substantial entropy reduction (up to 0.29 on Shopping and 0.21 on Terminal-Bench).
- **Task alignment is separable from task capability and generalizes across domains**: On Shopping-MMLU, where all 14 models saturate execution capability (NDCG spread of only 0.07), `CommitRank` still varies nearly threefold (0.28 to 0.81). On unsaturated GDPVal and Terminal-Bench, variance decomposition attributes 43%–50% of alignment variance to capability, while a substantial 39% on both tasks is orthogonal to capability. Cross-domain ranking concordance is high (Kendall's $W = 0.62, p=0.006$) and persists after residualizing out capability ($W = 0.58, p=0.017$).
- **Humans beat all LLMs via communication, not inference**: On the 5-product Prolific human-as-assistant study (concrete tier), humans reach 48.0±7.1% `CommitAcc@1`, beating the strongest LLM (GLM-5.1 at 36.9±6.0%) and nearly doubling the ~25% model median. In an inference-replay ablation where LLMs guess the product from human-conducted transcripts, median model `CommitAcc@1` jumps to 49.5% and 8 models surpass human guessing—proving the bottleneck is asking effective questions, not inferring answers from context.
- **Post-training improves recovery and calibration, and the simulator matches human users**: Both SFT and RL lift Qwen3.5-9B's CommitReward by ~2.5×, with RL cutting Confidently wrong from 53.0% to 18.8% (-34.2 points) and lifting Honestly uncertain from 32.0% to 57.5% (+25.5 points). Still, SFT (22.5%) and RL (27.5%) remain well below humans (48.0%) on the user-study items. A post-hoc human-as-user study pooled across three assistants confirms simulator fidelity within 1 SEM on CommitReward (0.98 human vs. 0.95 sim), CommitAcc@1 (40.9% vs. 42.0%), and $\mathbb{E}[T^*]$ (13.24 vs. 12.45).

## Highlights & Insights
- **Clean decoupling of task discovery from task execution**: Using an isolated-thread candidate ranker with empty-conversation calibration isolates communicative task alignment from downstream execution, and statistical variance decomposition establishes it as an independent, domain-general behavioral axis.
- **Inference replay nails the root cause in one clean experiment**: Feeding human transcripts to LLMs doubles their median accuracy from ~25% to 49.5%, immediately ruling out passive inference limits and pinpointing active information gathering as the missing capability.
- **Two-layer user simulator architecture transfers broadly**: Splitting the simulator into a constrained responder $\pi_u$ and a privileged intent evolver $E$ prevents ground-truth leakage while controlling vagueness across three tiers, offering a turnkey recipe for building interactive evaluation and RL environments in domains such as clinical triage, software scoping, or legal intake.

## Limitations & Future Work
- **Narrow post-training scope**: Due to compute constraints, SFT and GRPO are evaluated only on a single 9B no-think backbone (Qwen3.5-9B) in the capability-saturated Shopping setting; transfer to larger models, reasoning-enabled models, and capability-bound domains (GDPVal, Terminal-Bench) remains untested.
- **Human validation is limited to concrete intents**: Real Prolific users specified past Amazon purchases, which correspond to the concrete tier where the target is already known; abstract exploratory intents, preference drift, contradictions, and privacy-driven withholding are harder to validate empirically, and absolute metrics remain sensitive to evolver design.
- **Reasoning effort held at minimum**: All API models were queried with reasoning set to None or lowest, leaving open whether test-time compute or explicit internal belief tracking over candidate hypotheses can cure premature commitment.

## Related Work & Insights
- **vs Ambig-SWE / GDPVal**: Those benchmarks introduce realistic underspecification in coding and professional workflows but score end-to-end completion, conflating interpretation with execution; this paper isolates the alignment phase as a general POMDP wrapper applicable to any specifiable benchmark.
- **vs CollabLLM / STaR-GATE / ClarifyMT-Bench**: Prior clarification work focuses primarily on training better question-asking policies via preference data or contrastive self-training; this paper contributes a formal belief-entropy and four-quadrant diagnostic framework (`TotalIG`, calibration quadrants) alongside capability-vs-alignment decomposition.
- **vs Bayesian Preference Elicitation / DiscoverLLM**: While personalized alignment infers open-ended user preferences across dialogue, this paper grounds interaction in Clark & Brennan's mutual-modeling framework to recover concrete, verifiable task specifications $x^*$ as a prerequisite for reliable agency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates task alignment as a domain-general POMDP and cleanly proves via variance decomposition and inference replay that communication—not inference—is the bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 14 frontier models, 3 diverse domains, dual Prolific human studies, and SFT/GRPO post-training, though fine-tuning is restricted to one 9B model on Shopping.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp formalism, tight narrative flow, strong diagnostic figures, and full prompt and pipeline disclosure in the appendix.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, reusable paradigm for measuring and training interactive task alignment across any specifiable agent benchmark.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Operationalising the Superficial Alignment Hypothesis via Task Complexity](../../ICML2026/llm_alignment/operationalising_the_superficial_alignment_hypothesis_via_task_complexity.md)
- [\[ICLR 2027\] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment](efficient_best-of-n_policy_evaluation_for_inference-time_alignment.md)
- [\[ICLR 2027\] Can You Trust Your Preference Models? Stackelberg Games for Alignment](can_you_trust_your_preference_models_stackelberg_games_for_alignment.md)
- [\[ICLR 2027\] Weak-to-Strong On-Policy Distillation](weak-to-strong_on-policy_distillation.md)
- [\[ICLR 2027\] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL](harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end.md)

</div>

<!-- RELATED:END -->
