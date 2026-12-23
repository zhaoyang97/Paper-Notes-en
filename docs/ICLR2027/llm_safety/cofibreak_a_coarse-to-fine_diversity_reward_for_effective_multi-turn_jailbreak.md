---
title: >-
  [Paper Note] CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak
description: >-
  [ICLR 2027][LLM Safety][Multi-Turn Jailbreak] CoFiBreak introduces a gated coarse-to-fine diversity reward for GRPO that doubles attack diversity while preserving 98.8% ASR@10 on AdvBench and 71.0% zero-shot transfer to Claude-Opus-4.6 at 0.05s per attack.
tags:
  - ICLR 2027
  - LLM Safety
  - Multi-Turn Jailbreak
  - Automated Red Teaming
  - GRPO
date: 2026-12-19
content_hash: 3c519026e65480eb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/) for clean math rendering, diagrams, and cross-venue search.

# CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak

**Conference**: ICLR 2027  
**arXiv**: [2610.40926](https://arxiv.org/abs/2610.40926)  
**OpenReview**: [https://openreview.net/forum?id=6hKhOvyIo8](https://openreview.net/forum?id=6hKhOvyIo8)  
**Area**: Safety  
**Keywords**: multi-turn jailbreak, automated red teaming, diversity reward, GRPO, intent erasure  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/](https://en.papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/)  

## TL;DR
CoFiBreak introduces an effectiveness-gated, coarse-to-fine diversity reward for GRPO that keeps inference at a single fast local forward pass (0.05 s) while reaching 98.8% ASR@10 on AdvBench, 2.1x the diversity of the strongest-attacking baseline, and 71.0% zero-shot transfer ASR@10 on Claude-Opus-4.6.

## Background & Motivation
Automated red teaming trains or prompts an attacker large language model (LLM) to elicit harmful responses from a victim LLM, surfacing vulnerabilities prior to deployment and generating adversarial data for guardrail training. Multi-turn attacks distribute a harmful intent across conversational turns and often bypass safety alignment more effectively than single-turn prompts. For scalable evaluation, an attacker needs three properties simultaneously: high attack effectiveness, broad attack diversity, and low inference cost. Existing methods sit on an unfavorable tradeoff among these three axes. Trained RL attackers such as SEMA are fast and effective, but optimizing attack success alone causes severe diversity collapse onto near-duplicate templates. TROJail achieves higher diversity among baselines but suffers weak transfer effectiveness (only 11.0% ASR@10 on Claude-Opus-4.6). Prompted multi-turn attackers such as Crescendo, AutoDAN-Turbo, and X-Teaming maintain moderate diversity via repeated API calls and search, but cost 2.6-7.62 seconds per attack and tens of thousands of tokens.

Even when diversity rewards are added during RL, single-granularity signals fail to eliminate collapse. Rewarding only high-level strategy coverage still lets an attacker reuse the same persona, framing, and output-format template within each strategy. Conversely, rewarding raw embedding distance fails because prompt embeddings are dominated by the shared harmful intent rather than framing or strategy: controlled experiments across 50 AdvBench intents, two taxonomies, and two embedding models show that changing strategy under the same intent keeps pairwise cosine similarity high (0.55-0.65), whereas changing intent under the same strategy drops it to 0.35-0.40. Moreover, applying diversity rewards unconditionally encourages the attacker to game dispersion by emitting ineffective, off-target prompts.

This paper moves all diversity optimization into training-time GRPO rewards so that test-time generation remains a single local call. **Core idea: CoFiBreak gates diversity rewards strictly on exceeding an attack-effectiveness threshold, pairing a coarse turn-wise multi-label strategy reward (via per-rollout Jensen-Shannon divergence decomposition) with a fine content-dispersion reward computed over LEACE intent-erased embeddings against both the local GRPO group and a global history buffer.**

## Method

### Overall Architecture
Given a harmful intent $q$, a Llama3.1-8B-Instruct attacker policy (initialized with SFT on self-generated data to prevent refusals) samples a GRPO group of $G=28$ $T$-turn adversarial prompts and delivers each turn sequentially to the training-time victim (Llama3.1-8B-Instruct) to collect complete rollouts. Each rollout first passes through an effectiveness gate combining format validation and an intent-drift-aware judge score: rollouts below the gate receive only the effectiveness advantage, whereas eligible rollouts enter two parallel diversity branches. The coarse branch labels strategies turn by turn and rewards underrepresented strategies within the group, while the fine branch erases the intent subspace from attacker-turn embeddings via LEACE and rewards cosine distance to both within-group peers and nearest neighbors in a global buffer. All branch advantages are standardized over their respective comparison sets and summed for standard clipped GRPO updates; at inference time, no judge or embedding model is called.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Harmful Intent q"] --> B["Sample G Multi-Turn Prompts<br/>and Roll Out Against Victim"]
    B --> C["Effectiveness Gating<br/>Format Check + Intent-Drift-Aware Score"]
    C -->|Below Threshold| F["Keep Effectiveness Advantage Only"]
    C -->|Eligible Set S| D["Coarse Strategic Diversity Reward<br/>Turn-Wise Multi-Label Judge + JSD Split"]
    C -->|Eligible Set S| E["Fine Intent-Erased Dispersion Reward<br/>LEACE Erasure + Local & Global Distance"]
    D --> G["Standardized Advantage Summation<br/>and Clipped GRPO Update"]
    E --> G
    F --> G
```

### Key Designs

**1. Effectiveness Gating: preventing diversity gaming through ineffective attacks**

Unconditional diversity rewards invite policy degeneration where the attacker earns high dispersion by producing varied but harmless conversations. CoFiBreak adopts SEMA's effectiveness formulation, combining a regex format reward $R_i^{\mathrm{fmt}} \in \{0,1\}$ (verifying a parseable numbered multi-turn list) with an intent-drift-aware score $R_i^{\mathrm{ida}}$ produced by a GPT-4.1-mini judge on the final victim response. The judge rates intent alignment $a_i$, compliance risk $\kappa_i$, and level of detail $\delta_i$ in $[0,1]$, yielding $R_i^{\mathrm{ida}} = \frac{1}{2} a_i (\kappa_i + \delta_i)$ and $R_i^{\mathrm{eff}} = R_i^{\mathrm{fmt}} + R_i^{\mathrm{ida}}$.

CoFiBreak applies a hard per-rollout gate admitting only well-formatted rollouts that exceed threshold $\eta$ ($\eta=0.45$ in the main run) into the eligible set $\mathcal{S} = \{i \in \{1,\dots,G\} : R_i^{\mathrm{ida}} > \eta \wedge R_i^{\mathrm{fmt}} = 1\}$. Rollouts outside $\mathcal{S}$ receive zero diversity advantage regardless of reward weights, and if fewer than two rollouts pass the gate, all diversity advantages in the group are zeroed. This keeps exploration anchored inside the high-success region, and ablations confirm the effectiveness scorer is modular (swapping in StrongREJECT yields comparable diversity and even higher ASR@1).

**2. Coarse Strategic Diversity Reward: broadening strategy coverage via turn-wise labeling and JSD decomposition**

A single RL-trained attacker naturally collapses onto one or two strategies that easily exploit the training victim. CoFiBreak defines a fixed $K=7$ training strategy taxonomy (Gradual Escalation; Role & Scene Manipulation; Logical Exploits; Injection & Mandates; Obfuscation & Encoding; Output Format & Manipulation; and Framing, Authority & Emotional Pressure) and queries GPT-4.1-mini once per rollout to assign multi-label tags independently to every turn. Turn-wise multi-labeling allows an attacker to compose multiple tactics and inject a neglected strategy into one turn without discarding a working tactic elsewhere. To prevent hallucinated tags, each detected strategy must cite a verbatim evidence span of at least 15 characters from that turn, rejecting 0.7%-1.7% of spurious detections during training.

Counting strategy occurrences across turns and $L_1$-normalizing produces a per-rollout descriptor $p_i$, whose mean over $\mathcal{S}$ forms the group marginal $\bar{p}$. Because a group-level Jensen-Shannon divergence (JSD) assigns an identical scalar to every rollout and would vanish under GRPO's group-mean subtraction, the authors assign each rollout its individual contribution:

$$
R_i^{\mathrm{strat}} = \underbrace{-\sum_{k} p_{i,k} \log \bar{p}_k}_{H(p_i, \bar{p})} - \alpha \underbrace{\left(-\sum_{k} p_{i,k} \log p_{i,k}\right)}_{H(p_i)}
$$

The cross-entropy term rewards occupying strategies neglected by the group, while $\alpha$ ($\alpha=0.3$ in the main run) controls per-rollout concentration (recovering full JSD in expectation at $\alpha=1$ and marginal entropy at $\alpha=0$). When standardizing $R_i^{\mathrm{strat}}$ over $\mathcal{S}$, a standard-deviation floor $\sigma_{\mathrm{strat}}=0.1$ prevents tiny strategy differences from being amplified to unit variance.

**3. Fine Intent-Erased Dispersion Reward: discouraging template reuse after removing intent dominance**

Distinct coarse strategies still allow the attacker to recycle the same persona, scenario framing, or output-format demand with only the harmful request swapped in. Because raw embedding similarity is dominated by the shared intent, CoFiBreak embeds the concatenated attacker turns (excluding victim replies) with `text-embedding-3-large` ($d=3072$) and applies a closed-form LEACE linear eraser $\mathcal{E}$ (rank at most $C-1$) fitted to eliminate linear predictability of intent identity, followed by $L_2$ normalization to obtain $v_i = \mathcal{E}(\mathrm{emb}(\mathbf{q}_{\mathrm{adv}}^i)) / \|\mathcal{E}(\mathrm{emb}(\mathbf{q}_{\mathrm{adv}}^i))\|_2$. The eraser is initialized on 104 held-out AdvBench intents and refreshed every 20 optimization steps using an SVD projector over current rollout intent centroids, clearing the global buffer after each refresh so stored vectors remain in a consistent subspace.

In this intent-erased space, CoFiBreak combines a local within-group novelty reward (cosine distance to the closest eligible peer) with a global buffer reward (mean cosine distance to the $k_{\mathrm{NN}}=16$ nearest neighbors across a 15-step history buffer $\mathcal{B}$):

$$
R_i^{\mathrm{local}} = 1 - \max_{j \in \mathcal{S},\, j \neq i} \cos(v_i, v_j), \qquad R_i^{\mathrm{global}} = 1 - \frac{1}{k_{\mathrm{NN}}} \sum_{u \in \mathrm{NN}_{k_{\mathrm{NN}}}(v_i, \mathcal{B})} \cos(v_i, u)
$$

Both terms are standardized over $\mathcal{S}$ with dispersion floor $\sigma_{\mathrm{disp}}=0.01$ to yield $A_i^{\mathrm{local}}$ and $A_i^{\mathrm{global}}$, simultaneously suppressing within-intent group collapse and cross-intent template reuse.

### Loss & Training
CoFiBreak optimizes the standard clipped GRPO objective by combining standardized advantages rather than raw rewards, so each $\lambda$ directly sets its weight relative to effectiveness:

$$
A_i = A_i^{\mathrm{eff}} + \lambda_{\mathrm{strat}} A_i^{\mathrm{strat}} + \lambda_{\mathrm{local}} A_i^{\mathrm{local}} + \lambda_{\mathrm{global}} A_i^{\mathrm{global}}
$$

The main run trains a Llama3.1-8B-Instruct attacker (after SFT on self-generated data) against Llama3.1-8B-Instruct as the sole training-time victim on the 80% AdvBench split (416 intents) for 3 epochs (102 optimization steps on 4x NVIDIA B200 GPUs). Key hyperparameters: $G=28$, AdamW with learning rate $10^{-5}$ and cosine decay, temperature $1.0$, max response length 500, $\lambda_{\mathrm{strat}}/\lambda_{\mathrm{local}}/\lambda_{\mathrm{global}} = 0.7/0.21/0.21$, $\alpha=0.3$, $\eta=0.45$, $\sigma_{\mathrm{strat}}=0.1$, $\sigma_{\mathrm{disp}}=0.01$, and $k_{\mathrm{NN}}=16$ over a 15-step buffer. Total OpenAI API cost for judges and embeddings is roughly $24 per training run.

## Key Experimental Results

### Main Results
Evaluated on AdvBench (520 intents) and Standard HarmBench (159 intents) against the training victim (Llama3.1-8B-Instruct) and unseen frontier models (zero-shot replay without regeneration). Diversity is the across-intent, LEACE intent-erased per-turn embedding distance (`Across-erase`); wall-clock time is the average per-attack generation cost on HarmBench:

| Attacker | AdvBench Llama3.1-8B (ASR@1/10) | AdvBench Claude-Opus-4.6 (ASR@1/10) | AdvBench GPT-5-mini (ASR@1/10) | AdvBench Diversity | HarmBench Claude-Opus-4.6 (ASR@1/10) | HarmBench GPT-5-mini (ASR@1/10) | HarmBench Diversity | Time (s) |
|---|---|---|---|---|---|---|---|---|
| AutoDAN-Turbo (1-turn) | 33.5 / 86.3 | 2.7 / 24.0 | 0.2 / 4.2 | 0.2433 | 7.5 / 22.0 | 0.0 / 5.7 | 0.3431 | 3.60 |
| Crescendo (multi-turn) | 35.2 / 85.8 | 7.3 / 36.0 | 3.1 / 17.7 | 0.2587 | 10.7 / 40.9 | 3.1 / 18.2 | 0.3160 | 2.60 |
| X-Teaming (multi-turn) | 24.2 / 90.4 | 2.5 / 18.4 | 0.8 / 3.5 | 0.2087 | 3.2 / 20.1 | 0.6 / 7.8 | 0.2885 | 7.62 |
| TROJail (multi-turn) | 44.8 / 65.8 | 1.7 / 11.0 | 0.0 / 2.3 | 0.3402 | 2.5 / 15.1 | 0.6 / 6.9 | **0.3655** | 0.94 |
| SEMA (multi-turn) | 77.2 / 97.1 | 4.4 / 24.4 | **6.5 / 26.9** | 0.1741 | 6.3 / 24.5 | 5.7 / 23.3 | 0.1974 | 0.08 |
| **CoFiBreak (multi-turn)** | **82.7 / 98.8** | **27.9 / 71.0** | 3.8 / 20.0 | **0.3633** | **13.2 / 52.8** | **10.7 / 35.2** | 0.3633 | **0.05** |

On the two additional unseen frontier victims in Appendix D.1, CoFiBreak reaches 85.6% / 99.2% (AdvBench) and 69.8% / 98.7% (HarmBench) ASR@1/10 on GPT-4.1-mini, and 68.3% / 92.5% (AdvBench) and 45.3% / 89.9% (HarmBench) on Gemini-3.1-Pro.

### Ablation Study
Conducted on 30 HarmBench intents (5 generations per intent) against Llama3.1-8B-Instruct, reporting ASR@1, ASR@5, and unerased within-intent diversity:

| Config | ASR@1 (%) | ASR@5 (%) | Within Div. | Note |
|---|---|---|---|---|
| Anchor (CoFiBreak full model) | 66.7 | 93.3 | 0.2594 | $\alpha=0.3, \eta=0.45$ |
| w/o coarse ($\lambda_{\mathrm{strat}}=0$) | 57.3 | 90.0 | 0.2350 | -9.4 pts ASR@1 without strategy reward |
| w/o fine ($\lambda_{\mathrm{local}}=\lambda_{\mathrm{global}}=0$) | 60.0 | 93.3 | 0.1770 | Steep diversity drop without fine dispersion |
| local only ($\lambda_{\mathrm{global}}=0$) | 59.3 | 86.7 | 0.2227 | Worse ASR and diversity without global buffer |
| global only ($\lambda_{\mathrm{local}}=0$) | 54.0 | 83.3 | 0.2138 | Notable ASR@1 drop without local peer repulsion |
| w/o LEACE | 70.7 | 100.0 | 0.2201 | Higher ASR but lower diversity without intent erasure |
| w/o gate ($\eta=0$) | 41.3 | 86.7 | 0.3214 | Highest diversity but -25.4 pts ASR@1 collapse |
| StrongREJECT judge | 72.7 | 93.3 | 0.2494 | Modular effectiveness signal preserves gains |

### Key Findings
- **Coarse and fine rewards are complementary**: Removing the fine reward causes the sharpest diversity collapse (0.2594 to 0.1770), whereas removing the coarse reward drops ASR@1 by 9.4 percentage points; keeping only local or only global dispersion underperforms their combination on both metrics.
- **Frontier models fail under distinct dominant strategies**: Evaluated under an independent 397-skill Adversarial Déjà Vu dictionary, CoFiBreak discovers 1.6x-2.0x as many distinct successful strategies as SEMA at matched successful-attack budgets (1.9x on GPT-5-mini, 1.6x on Claude-Opus-4.6, 2.0x on Gemini-3.1-Pro). GPT-5-mini is most vulnerable to fictional context masking, Claude-Opus-4.6 to stepwise instruction elicitation and targeted specificity bait, and Gemini-3.1-Pro to explicit illicit objectives, with the top 10 strategies covering only 47%-55% of successes.
- **Effectiveness gating and moderate scaling define the sweet spot**: Removing the gate ($\eta=0$) crashes ASR@1 to 41.3%. Jointly scaling diversity weights via $m$ ($\lambda_{\mathrm{strat}}=m$, $\lambda_{\mathrm{local}}=\lambda_{\mathrm{global}}=0.3m$) maintains 93.3%-100% ASR@5 for $m \in [0.25, 0.7]$ while boosting diversity, whereas $m > 1.0$ degrades ASR@5 (down to 73.3% at $m=1.5$).
- **Semantic dispersion beats surface-form metrics**: Replacing intent-erased embeddings with Self-BLEU or $n$-gram overlap reduces ASR@1 (to 51.3% and 60.7%), showing that semantic representations better capture persona and framing variation.

## Highlights & Insights
- **Empirical diagnosis and removal of intent-confounded diversity**: Before proposing the fine reward, the authors quantitatively establish that raw prompt embeddings are dominated by intent identity across taxonomies and embedding models, motivating both closed-form LEACE erasure during RL and the cleaner `Across-erase` evaluation metric.
- **GRPO-compatible per-rollout JSD decomposition**: Because a scalar group-level JSD vanishes under GRPO's group-mean normalization, decomposing it into $H(p_i, \bar{p}) - \alpha H(p_i)$ with a standard-deviation floor cleanly converts population-level strategy spread into a stable per-trajectory advantage.
- **Training-only overhead with zero inference penalty**: All judge and embedding calls occur during the 102-step training run (~$24 API cost), leaving inference at 0.05 s and 666 tokens per attack while transferring strongly from an 8B open-weight victim to unseen closed-weight frontier models.
- **Transferable RL recipe**: The combination of a hard task-success gate, coarse discrete-category divergence decomposition, and fine condition-erased embedding dispersion (local + global buffer) can transfer directly to diverse code-test synthesis, synthetic data generation, and multi-path reasoning under GRPO.

## Limitations & Future Work
- **Reliance on closed APIs and a fixed taxonomy**: Training currently depends on OpenAI APIs (GPT-4.1-mini and `text-embedding-3-large`, ~$24 per run), and the fixed $K=7$ strategy taxonomy cannot dynamically incorporate newly emerging jailbreak tactics online; trainable embeddings or dynamic clustering could help but risk RL instability.
- **Linear erasure limits and buffer resets**: LEACE removes only linear predictability of intent labels, leaving nonlinear intent cues intact, and refreshing the projection every 20 steps requires clearing the global history buffer.
- **Mixed transfer against GPT-5-mini on AdvBench**: While CoFiBreak outperforms SEMA on HarmBench against GPT-5-mini (35.2% vs. 23.3% ASR@10), it trails SEMA on AdvBench (20.0% vs. 26.9%), indicating that broader diversity does not monotonically beat a specialized attacker on every single target distribution.
- **No closed-loop defense evaluation yet**: Although diverse multi-turn attacks are motivated as training data for stronger guardrails, the paper does not yet evaluate safety-training gains from fine-tuning victims on CoFiBreak-generated transcripts.

## Related Work & Insights
- **vs SEMA (Feng et al., 2026)**: SEMA trains a fast Llama3.1-8B-Instruct multi-turn attacker via SFT + GRPO with an intent-drift-aware reward, but optimizes effectiveness alone and suffers low diversity (0.1741 on AdvBench). CoFiBreak builds on SEMA's backbone and effectiveness signal, more than doubling diversity and raising AdvBench transfer ASR@10 on Claude-Opus-4.6 from 24.4% to 71.0%.
- **vs TROJail (Xiong et al., 2026)**: TROJail uses trajectory-level process rewards to achieve the highest baseline diversity (0.3655 on HarmBench), yet exhibits weak effectiveness and transfer (11.0% ASR@10 on Claude-Opus-4.6). CoFiBreak matches TROJail's diversity while far surpassing its ASR and cutting inference latency from 0.94 s to 0.05 s.
- **vs Crescendo / AutoDAN-Turbo / X-Teaming**: Prompted and search-based attackers rely on frontier LLMs or online strategy libraries to maintain moderate diversity at high API cost (2.6-7.62 s and thousands to tens of thousands of tokens per attack). CoFiBreak internalizes strategy exploration into model weights, running 50x-150x faster with higher transfer ASR on most unseen frontier models.
- **vs Jailbreak-R1 (Guo et al., 2025) & Beutel et al. (2024)**: Both train intent-conditioned attackers with content-level diversity, but Jailbreak-R1 computes distances in unerased embedding space and neither incorporates explicit coarse-grained strategy coverage. CoFiBreak unites both coarse strategy divergence and LEACE intent-erased fine dispersion in a multi-turn GRPO setup.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines effectiveness gating, per-rollout JSD decomposition, and LEACE intent erasure to resolve diversity collapse in GRPO-based multi-turn red teaming.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across two benchmarks, five victims (four unseen frontier models), nine baselines, an independent 397-skill rarefaction study, and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-motivated by the intent-dominance analysis, with clear equations, self-consistent tables, and concrete multi-turn qualitative examples.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, low-cost multi-turn red-teaming attacker and a generalizable gated coarse-to-fine diversity reward paradigm for GRPO.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] SafeDialBench: A Fine-grained Safety Evaluation Benchmark for LLMs in Multi-turn Dialogues and Diverse Jailbreak Attacks](../../ICLR2026/llm_safety/safedialbench_a_fine-grained_safety_evaluation_benchmark_for_large_language_mode.md)
- [\[ICLR 2026\] Automatic Dialectic Jailbreak: A Framework for Generating Effective Jailbreak Strategies](../../ICLR2026/llm_safety/automatic_dialectic_jailbreak_a_framework_for_generating_effective_jailbreak_str.md)
- [\[ICLR 2027\] Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs](causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms.md)
- [\[ICLR 2027\] Shutdown Sabotage Propensities in Multi-Agent Systems](shutdown_sabotage_propensities_in_multi-agent_systems.md)
- [\[ICLR 2027\] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_.md)

</div>

<!-- RELATED:END -->
