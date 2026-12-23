---
title: >-
  [Paper Note] MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation
description: >-
  [ICLR 2027][Robotics & Embodied AI][Vision-and-Language Navigation] MOON equips a frozen VLN policy with a conformal-calibrated deviation judge that clears visual history to break behavioral inertia and a GRPO-trained recovery LoRA, boosting R2R-CE SR by +5.2 and RxR-CE SR by +6.0 with <1% extra parameters.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Vision-and-Language Navigation
  - Deviation Recovery
  - GRPO
date: 2026-12-19
content_hash: 4b7aad736154a85c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio/) for clean math rendering, diagrams, and cross-venue search.

# MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation

**Conference**: ICLR 2027  
**arXiv**: [2610.33546](https://arxiv.org/abs/2610.33546)  
**OpenReview**: [https://openreview.net/forum?id=enCg96m4Dp](https://openreview.net/forum?id=enCg96m4Dp)  
**Code**: [https://github.com/AutoLab-SAI-SJTU/MOON](https://github.com/AutoLab-SAI-SJTU/MOON)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-and-Language Navigation, Deviation Recovery, Behavioral Inertia, History Clearing, GRPO  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio/](https://en.papernotes.org/ICLR2027/robotics/moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio/)  

## TL;DR
To overcome behavioral inertia—where retained visual history stops vision-and-language navigation (VLN) policies from turning after a route deviation—MOON attaches two lightweight LoRA modules (<1% extra parameters) to a frozen VLN policy: a conformal-calibrated deviation judge that decides when to clear history and a GRPO-trained recovery policy that learns how to recover, raising R2R-CE and RxR-CE success rates by 5.2 and 6.0 points and boosting zero-shot HM3D-OVON by 16.5 points without retraining.

## Background & Motivation
Recent vision-and-language navigation (VLN) policies built on pretrained vision-language models (VLMs)—such as NaVIDA, NaVILA, StreamVLN, and Uni-NaVid—condition on accumulated visual history to track progress along natural-language instructions. Yet long-horizon navigation in continuous 3D environments remains fragile: a single wrong action can push the agent off the reference route, and subsequent errors rapidly compound into failure. Prior deviation-recovery approaches (e.g., CorrectNav, DecoVLN, BudVLN) retrain the entire navigation policy on synthesized corrective trajectories or reinforcement learning, leaving a fundamental question unexamined: once a fixed policy goes off route, does its retained visual history help it backtrack, or does it actively impede recovery?

Through paired interventions in Habitat across four frozen VLN policies spanning three distinct visual-memory mechanisms, the authors uncover a sharp, counterintuitive tension. On route, clearing the visual history drops pooled success from 76.0% to 48.3%; at deviation onset (more than 2 m from the reference route), clearing the history more than doubles pooled success from 13.7% to 28.6%. Crucially, this harm is not primarily caused by misleading off-route frames: at delayed states (at least 10 steps after onset), stripping away only the post-deviation frames while keeping the on-route prefix raises success merely from 13.1% to 16.3%, far short of the 26.3% achieved by full clearing. Even shuffling the history, swapping in a history from another scene, or filling the same length with current-frame copies or noise preserves most of the deficit. Action statistics reveal why: after a forward step at deviation onset, a shortest-path expert turns in 98.1% of states, whereas frozen policies with retained history keep going straight without turning in 48.1% of states—a rate that plummets to 10.9% once history is cleared. The authors term this history-induced resistance to turning **behavioral inertia**.

Clearing alone, however, leaves most deviations unresolved under greedy decoding. Yet on deviation states where the retained greedy rollout fails, drawing eight samples after clearing raises pass@8 coverage from 30.3% (retained) to 61.6% (cleared), showing that clearing unlocks viable recoveries that a single greedy rollout misses. **Core idea: keep the base VLN policy frozen and attach two lightweight LoRA modules—a split-conformal calibrated deviation judge that learns when to clear visual history, and a GRPO-trained recovery policy that consolidates cleared sampling successes into a single greedy rollout.**

## Method

### Overall Architecture
MOON wraps a frozen monocular RGB navigation policy $\pi_\theta$ (NaVIDA-Qwen3VL, built on Qwen3-VL-4B-Instruct) with two lightweight LoRA adapters: a deviation judge $f_\phi$ and a recovery policy $\pi_{\theta,\psi}$. At deployment, the agent runs strictly under the frozen base policy $\pi_\theta$ while the judge evaluates each non-stop decision point using the instruction, visual history, recent actions, and the base policy's proposed action chunk. When the smoothed deviation score crosses a conformal-calibrated threshold, MOON raises a one-time alarm, clears the visual history down to the current frame, and hands control to the recovery policy $\pi_{\theta,\psi}$, which re-accumulates history from that point and acts greedily until the episode ends.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: instruction + current frame + history"] --> B["Frozen base policy proposes action chunk"]
    B --> C["Deviation Judge<br/>Scores history, recent actions & proposed chunk<br/>with sliding-window log-odds"]
    C -->|score <= threshold| F["Execute chunk & append to history"]
    C -->|score > conformal threshold| D["Conformal Calibration & History Clearing<br/>Clear visual history once per episode"]
    D --> E["GRPO Recovery Policy<br/>Take over & decode recovery chunk greedily"]
    E --> F
    F -->|episode ongoing| A
```

### Key Designs

**1. Deviation Judge: identifying persistent off-route states using lookahead labels and proposed chunks**

Because clearing history on route severely degrades navigation, the judge must distinguish harmless, self-correcting excursions from genuine deviations. To label training rollouts of the frozen policy without access to routes at test time, a decision point is marked `LOST` only if the agent is currently farther than $S_d = 2\text{ m}$ from the reference route and remains beyond $S_d$ for at least half of a lookahead horizon $V_t = \{t+3, t+6, t+9, t+12, t+15\} \cap [0, T)$; otherwise it is labeled `OK`. Empirically, 55%–65% of states exceeding $S_d$ but labeled `OK` still belong to episodes that succeed, compared with under 18% for `LOST` states, cleanly separating transient drift from real failure.

At each non-stop decision point, the judge reads the instruction, up to nine evenly spaced frames ending with the current frame, the last twelve executed atomic actions, and the proposed next action chunk $c_t$—including $c_t$ lets the judge see whether the base policy is about to persist in a bad direction. Implemented as a LoRA adapter $\phi$ outputting a single classification token, the judge converts its `LOST`/`OK` probabilities into a log-odds margin and averages over the last $W=3$ judged decision points to suppress single-step noise:

$$m_t = \log \frac{p_\phi(\mathrm{LOST} \mid E_t)}{p_\phi(\mathrm{OK} \mid E_t)}, \qquad \bar{m}_t = \frac{1}{|\mathcal{W}_t|} \sum_{s \in \mathcal{W}_t} m_s$$

**2. Conformal Calibration & History Clearing: breaking behavioral inertia under bounded false alarms**

Setting an arbitrary alarm threshold risks interrupting episodes that the base policy would otherwise complete. MOON applies split conformal prediction to bound this false-alarm rate: 15% of training reference paths are held out (half for selection, half for calibration), and each held-out calibration episode completed by the frozen policy $\pi_\theta$ is scored by its peak smoothed deviation score $Z_e = \max_t \bar{m}_t$. Sorting these $n$ scores yields a threshold for a target risk level $\alpha$:

$$\tau = Z_{(\lceil (n+1)(1-\alpha) \rceil)}, \qquad t_a = \min \{t : \bar{m}_t > \tau\}$$

Under exchangeability, a new episode that $\pi_\theta$ would complete is interrupted with probability at most $\alpha$. Before $t_a$, the deployed system is identical to $\pi_\theta$; once $\bar{m}_t > \tau$, the history is cleared to the current frame alone to break behavioral inertia, and control transfers permanently to the recovery policy (at most one clearing per episode, as a second reset yields no additional gain).

**3. GRPO Recovery Policy: distilling cleared sampling successes into a single greedy rollout**

Clearing history unlocks viable recoveries under repeated sampling, but deployment allows only a single greedy rollout with no oracle to pick among candidates. Supervised fine-tuning (SFT) on shortest-path expert demonstrations from alarm states actually degrades performance below the base policy, because the expert heads directly toward a goal that the cleared policy cannot observe.

MOON therefore trains a zero-initialized recovery LoRA $\psi$ with Group Relative Policy Optimization (GRPO) directly from cleared alarm states collected on training rollouts. From each alarm state, $G=8$ rollouts are sampled after clearing and scored solely on the post-alarm suffix using a suffix-SPL reward, where a floor $\lambda \in (0,1)$ keeps every successful recovery strictly above every failure:

$$R_i = \mathbf{1}[\mathrm{succ}_i] \left(\lambda + (1-\lambda)\frac{d_0}{\max(d_0, L_i)}\right)$$

Here $d_0$ is the geodesic distance from the alarm state to the goal and $L_i$ is the suffix path length. Group-relative normalization provides a critic-free advantage baseline. Crucially, clearing also accelerates RL training: at iteration 1, cleared alarm states achieve 50.8% pass@8 versus 22.7% with retained history, drastically reducing all-failure groups that carry zero learning signal.

### Loss & Training
- **Frozen base policy**: NaVIDA-Qwen3VL (4.44B parameters), using Qwen3-VL-4B-Instruct trained on 4.92M samples across R2R-CE, RxR-CE, DAgger, and ScaleVLN, then frozen completely.
- **Deviation judge training**: Trained with cross-entropy on 200,529 balanced `OK`/`LOST` decision points from R2R-CE, RxR-CE, and ScaleVLN rollouts using a rank-32 LoRA (alpha=64, +23.6M parameters) on LLM Q/K/V/O projections; checkpoint at step 1,500 is selected by episode recall at $\alpha=5\%$ on the held-out selection split.
- **Conformal calibration & alarm pool**: Thresholds are calibrated per dataset—$\alpha=10\%$ ($n=635, \tau=2.54$) for R2R-CE and $\alpha=7.5\%$ ($n=1103, \tau=3.33$) for RxR-CE. Offline alarms at $\alpha=5\%$ on the training splits yield 5,510 start states for recovery training.
- **Recovery GRPO training**: Zero-initialized rank-16 LoRA (alpha=32, +12.4M parameters) on LLM Q/K/V/O projections, four vision-block attention layers, and the vision merger. Trained for 20 iterations (128 alarm states/iter, $G=8$ rollouts/state at temperature 1.6, 20,480 rollouts total), with PPO clipping $[0.8, 1.28]$ (dual clip 3 for negative advantages), KL weight $\beta=0.04$, $\lambda=0.3$, and linear LR decay from $5\times 10^{-5}$ to $3\times 10^{-5}$. A zero-mean counterfactual stop advantage term is also included in training, though ablations show removing it has no statistically significant impact on SR.

## Key Experimental Results

### Main Results
Comparison against leading monocular RGB general-purpose and recovery-oriented VLN models on R2R-CE (1,839 episodes) and RxR-CE (3,669 episodes) val-unseen splits under greedy decoding:

| Method | Params | R2R-CE NE↓ | R2R-CE OS↑ | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE NE↓ | RxR-CE SR↑ | RxR-CE SPL↑ | RxR-CE nDTW↑ |
|--------|--------|------------|------------|------------|-------------|------------|------------|-------------|--------------|
| CorrectNav (AAAI26)† | 7B | 4.24 | 67.5 | 65.1 | **62.3** | 4.09 | 69.3 | 63.3 | **75.2** |
| ReflectVLN (arXiv26)† | 6B | 4.19 | 67.3 | 62.8 | 58.5 | 3.98 | 66.0 | 57.2 | – |
| DualVLN (ICLR26) | 7B | 4.05 | 70.7 | 64.3 | 58.5 | 4.58 | 61.4 | 51.8 | 70.0 |
| FutureNav-4B (arXiv26) | 4B | 4.24 | 70.2 | 65.4 | 61.3 | 4.60 | 60.9 | 52.8 | 68.0 |
| Qwen-RobotNav-4B (arXiv26) | 4B | 4.22 | 73.6 | 66.9 | 60.5 | 4.15 | 71.3 | 61.5 | 68.6 |
| Qwen-RobotNav-8B (arXiv26) | 8B | 4.36 | 72.7 | 65.7 | 59.6 | 4.16 | **73.4** | **63.5** | 69.9 |
| Base (NaVIDA-Qwen3VL) | 4B | – | – | 63.8 | 59.0 | – | 64.9 | 55.9 | – |
| **MOON (Ours)** | **4B** | **3.56** | **75.9** | **69.0** | **62.3** | **3.75** | 70.9 | 60.8 | 72.4 |

Furthermore, evaluated **zero-shot on HM3D-OVON val-unseen** with both adapters and the R2R-CE threshold unchanged, MOON lifts the frozen base from **40.7 SR / 21.7 SPL** to **57.2 SR / 35.4 SPL**, outperforming both zero-shot baselines (NavFoM 45.2 / 31.9, JanusVLN 44.9 / 31.7) and models trained directly on HM3D-OVON (ABot-N0 54.0 / 30.5, Qwen-RobotNav-4B 53.1 / 20.9).

### Ablation Study
Ablations on R2R-CE val-unseen covering core modules, alarm triggers, and recovery training recipes:

| Axis | Config | SR↑ | SPL↑ | Note |
|------|--------|-----|------|------|
| Components | Base (frozen) | 63.8 | 59.0 | Frozen base policy |
| Components | Recovery only (no judge, active from step 0) | 59.9 | 54.5 | Drops below base without judge ($p=3\times 10^{-12}$) |
| Components | Judge + Clear (no recovery) | 65.6 | 59.0 | Clearing alone at alarms adds +1.8 SR ($p=0.018$) |
| Components | Judge + Recovery (no clearing at deployment) | 67.4 | 60.5 | Trained recovery policy tolerates retained history better |
| Components | **Full MOON (Judge + Clear + Recovery)** | **69.0** | **62.3** | Full system (+5.2 SR / +3.3 SPL) |
| Trigger | Random trigger (clear only / + recovery) | 58.2 / 60.4 | – | Same alarm budget at random depths hurts performance |
| Trigger | Ground-truth trigger (clear only / + recovery) | 69.0 / 71.2 | – | Catches 76.3% of base failures, showing detection headroom |
| Training | SFT (shortest-path demos from alarms) | 62.9 | 57.6 | Expert pursues goals unseen after clearing, hurting SR |
| Training | $\text{GRPO}_{\text{start}}$ (rollouts from step 0) | 66.2 | 59.5 | Less focused on off-route alarm states |
| Training | $\text{GRPO}_{\text{keep}}$ (history retained in train & test) | 66.2 | 60.3 | Weaker at matched comparison iter (67.4 at iter 15) |

### Key Findings
- **Timing and recovery are both indispensable**: A random trigger with matched alarm frequency degrades SR below the base even with the recovery policy (60.4 vs 63.8), and running the recovery policy from step 0 drops SR to 59.9. When triggered by the judge, clearing alone adds +1.8 SR and the GRPO recovery policy adds another +3.4 SR.
- **Strong net rescue ratio at minimal compute cost**: On R2R-CE, the judge alarms on 56.3% of base failures and 13.0% of base successes, rescuing 164 failures while breaking 68 successes (+96 net, exact McNemar $p=2\times 10^{-10}$). On RxR-CE, it rescues 317 versus breaking 97 (+220 net, $p=2\times 10^{-28}$). Both adapters add only 36.0M parameters (+0.81%) and increase per-action latency from 498 ms to 507 ms (+1.8%).
- **Deviation detection bounds total gain**: Alarms fire a median of 13 atomic steps after deviation onset on R2R-CE and 21 on RxR-CE, and 43.7% of R2R-CE failures never trigger an alarm. Replacing the judge with a ground-truth trigger lifts the same recovery policy to 71.2 SR.
- **Query-interval sensitivity**: Querying the judge every 2 or 4 decision points instead of every decision point yields similar total alarm counts (535 and 540 vs 527) but fires later, dropping R2R-CE SR from 69.0 to 67.9 and 67.0.

## Highlights & Insights
- **Rigorous causal diagnosis of behavioral inertia**: Across 17 history constructions—including prefix truncation, shuffling, cross-scene swapping, current-frame copies, and token-matched noise—the authors refute the intuitive assumption that off-route visual frames mislead the policy, proving that the mere presence and length of visual history locks imitation-trained policies into continuing straight. This diagnostic section is the paper's standout "aha" contribution.
- **Split conformal prediction as a non-invasive embodied safety gate**: Because false-positive clearing harms on-route success, calibrating the alarm threshold on base-completed episodes gives a principled upper bound on interrupting successful runs while leaving unalarmed episodes untouched. This plug-in gating pattern transfers cleanly to autonomous driving takeovers and robotic manipulation anomaly recovery.
- **History clearing as an RL exploration multiplier**: Clearing history at GRPO start states jumps iteration-1 pass@8 from 22.7% to 50.8%, converting sparse-reward all-failure groups into informative gradient updates. Breaking stale context inertia offers a general lever for improving sample efficiency in long-horizon embodied RL.

## Limitations & Future Work
- **Closed-loop deployment evaluated on a single backbone**: Although the Section 2 analysis spans four policies with three memory architectures, full MOON training and closed-loop evaluation are conducted only on NaVIDA-Qwen3VL; verifying gains on streaming KV-cache (StreamVLN) or online token-merging (Uni-NaVid) policies remains open.
- **Detection latency and calibration shift**: Median alarm delays of 13–21 steps and 43.7% missed R2R-CE failures cap recovery potential. Moreover, the authors candidly note that $\alpha$ values (10% and 7.5%) were selected among candidate levels on val-unseen, and scene shift causes empirical false-alarm rates on R2R-CE (13.0%) to slightly exceed the nominal 10% bound.
- **Cost of hard one-shot clearing**: Clearing still breaks 5.8% (R2R-CE) and 4.1% (RxR-CE) of base-completed episodes and is restricted to at most one reset per episode. Future work could pursue earlier internal deviation cues and teach policies selective or soft forgetting from within rather than relying on an external hard wipe.

## Related Work & Insights
- **vs CorrectNav / DecoVLN / BudVLN**: These methods retrain the full VLN policy on synthesized corrective trajectories and evaluate only end-to-end episodes, obscuring how visual history affects recovery. MOON keeps the base policy frozen, decouples when to forget from how to recover with 0.81% extra parameters, and achieves higher R2R-CE SR (69.0 vs 65.1 / 56.3 / 57.6).
- **vs Attention-Head Deviation Detection (Jeong et al., 2026) & ReflectVLN**: Jeong et al. detect deviation from frozen VLA attention heads and hand off to a separate backtracking controller without clearing the VLA's context, leaving memory unsynchronized; ReflectVLN adds a separate intention-reflection agent. MOON resets history in place and switches to a lightweight recovery LoRA on the same backbone, avoiding both context mismatch and multi-model overhead.
- **vs History-Dependence Fixes in Imitation Learning (Copycat / BPP / RePO-VLA)**: Classical remedies alter training or replace history globally throughout an episode, and RePO-VLA clears history only in manipulation recovery training data without test-time detection. MOON demonstrates that visual history is helpful on route and harmful off route, motivating on-demand test-time clearing rather than global history removal.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpointing behavioral inertia through paired causal interventions and solving it via conformal-gated forgetting plus GRPO recovery is remarkably sharp and original.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Four-policy diagnostic analysis across 17 history interventions, strong R2R-CE/RxR-CE results, zero-shot HM3D-OVON gains, and thorough statistical tests—tempered only by single-backbone deployment.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary clarity, tightly coupled figures and tables, and unusually candid reporting of limitations and calibration details.
- Value: ⭐⭐⭐⭐⭐ Directly reusable plug-in architecture and actionable insight for any history-conditioned embodied VLA or navigation policy.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SimpleVLN: Towards Simple and Frontier Vision-Language Navigation](simplevln_towards_simple_and_frontier_vision-language_navigation.md)
- [\[ICLR 2027\] When Do Discrete Actions Make Good Continuous Controllers?](when_do_discrete_actions_make_good_continuous_controllers.md)
- [\[ICLR 2027\] VoLN: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method](voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)
- [\[ICLR 2026\] Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-Language Navigation](../../ICLR2026/robotics/ground_slow_move_fast_a_dual-system_foundation_model_for_generalizable_vision-la.md)

</div>

<!-- RELATED:END -->
