---
title: >-
  [Paper Note] Closing the Replay-Policy Loop: Adaptive Replay Curriculum and Future-Guided Policy Optimization for Online Goal-Conditioned Reinforcement Learning
description: >-
  ARCPO adapts replay using recent training success and learns shared critic representations from future goals and task rewards, improving final success on sparse-reward PointMaze benchmarks.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Experience Replay
  - Contrastive Learning
  - Sparse Rewards
content_hash: d8ed74701b308867
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/closing_the_replay-policy_loop_adaptive_replay_curriculum_and_future-guided_poli/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/closing_the_replay-policy_loop_adaptive_replay_curriculum_and_future-guided_poli/) for clean math rendering, diagrams, and cross-venue search.

# Closing the Replay-Policy Loop: Adaptive Replay Curriculum and Future-Guided Policy Optimization for Online Goal-Conditioned Reinforcement Learning

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.09383](https://arxiv.org/abs/2612.09383)  
**Code**: [https://github.com/Xuerui-Wang-oss/ARCPO](https://github.com/Xuerui-Wang-oss/ARCPO)  
**Area**: Reinforcement Learning  
**Keywords**: goal-conditioned reinforcement learning, experience replay, contrastive learning, temporal difference, sparse rewards  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/closing_the_replay-policy_loop_adaptive_replay_curriculum_and_future-guided_poli/](https://en.papernotes.org/AAAI2027/reinforcement_learning/closing_the_replay-policy_loop_adaptive_replay_curriculum_and_future-guided_poli/)  

## TL;DR

ARCPO uses recent training success to adapt the replay curriculum and shares representations between contrastive future-goal supervision and reward-grounded temporal-difference (TD) estimation, raising final success on PointMaze-Medium from 0.54 for the strongest baseline to 0.96.

## Background & Motivation

In online goal-conditioned reinforcement learning (GCRL), a policy must change its behavior according to the goal it is given. The agent updates its policy as it interacts with the environment. When success takes a long sequence of appropriate actions, the replay buffer may accumulate many trajectories without a single instance of reaching the intended goal. Hindsight Experience Replay (HER) treats an outcome actually reached later as the new goal, extracting supervision from failures, but does not tell the learner which trajectories to replay first. Early in training, trajectories that spread across the goal space can reveal more possible outcomes. Once the policy becomes more competent, it is more useful to revisit trajectories that made substantial progress toward their intended goals.

Even with useful trajectories, sparse rewards force an ordinary TD estimator to propagate the success signal back to early actions over many updates. Contrastive supervision, by comparison, can find future-goal pairs in any trajectory, but those pairs do not directly tell the actor how valuable an action is for its current task goal. The two bottlenecks interact online: replay determines what the critic sees, the critic guides policy updates, and the updated policy changes the data collected next. **Core idea: let recent training performance set the pace of the replay curriculum, use future-goal pairs to shape the representation, and use task rewards to determine action values on that representation.**

## Method

### Overall Architecture

ARCPO collects exploratory trajectories with the current policy in each training cycle, then uses the Adaptive Replay Curriculum to build minibatches. The Dual-Head Contrastive Critic learns future reachability and reward-grounded values from the same minibatch; the TD-Guided Actor Update evaluates the actor's actions using only the value head. The training success rate feeds into the next epoch's curriculum. At test time, given the current observation and goal, the actor outputs a continuous control action directly, without sampling future goals or querying the replay buffer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    E["Exploratory trajectories"] --> B["Replay buffer"]
    E -.->|Success rate for the next epoch| R["Adaptive Replay Curriculum"]
    B --> R
    R -->|Curriculum minibatch| C["Dual-Head Contrastive Critic"]
    C -->|TD action value| A["TD-Guided Actor Update"]
    A --> P["Goal-conditioned policy"]
    P -.->|Later exploration| E
    P -->|Given observation and goal at test time| O["Continuous control action"]
```

### Key Designs

**1. Adaptive Replay Curriculum: Cover more achieved goals first, then give more weight to relative progress**

Replay scores entire trajectories rather than ranking individual steps by TD error. The diversity score $d_i$ is the mean squared Euclidean distance of the achieved goals in the trajectory from their centroid, including both endpoints and retaining every goal dimension. It measures within-trajectory spread, not coverage of places other trajectories have missed. For the goal-progress score $q_i$, ARCPO divides the final distance to the desired goal by the initial distance, adding $10^{-8}$ to the denominator. A zero-centered Gaussian kernel with bandwidth $0.5$ then maps that ratio to $(0,1]$. Less distance remaining relative to the starting distance produces a higher score. Normalizing by the initial distance is intended to avoid rewarding trajectories merely for starting near the goal. The score still uses only the endpoints and cannot tell whether the trajectory navigated around an obstacle.

After adding a small constant to the scores, ARCPO normalizes each score across the candidate pool to obtain $\tilde d_i$ and $\tilde q_i$. The weight $\lambda_{e,c}$ stays fixed during each cycle and gives goal progress a mixture share of $\lambda_{e,c}/(1+\lambda_{e,c})$:

$$
P_{e,c}(\tau_i) = \frac{\tilde d_i + \lambda_{e,c}\tilde q_i}{1+\lambda_{e,c}}.
$$

Trajectories are sampled with replacement; one valid transition is then drawn uniformly from each. At the end of each cycle, the weight is multiplied by $\exp(\eta_e/C)$ and capped, where $C$ is the number of cycles per epoch. Before the cap is reached, the factors compound to $\exp(\eta_e)$ over the epoch. The weight starts at $0.1$ and is capped at $5$, so diversity never disappears from the mixture. At the end of each epoch, the algorithm adds its exploratory success rate to a window of up to $50$ epochs. It uses the slow setting if the window contains fewer than $5$ epochs or its maximum success rate is at most $10^{-6}$. Otherwise, empirical quantiles $0.33$ and $0.66$, computed with the current epoch included, define low, middle, and high bands. The bands multiply the base growth rate by $0.5$, $1$, or $2$; exponential smoothing gives the old rate a weight of $0.7$ when computing the next rate. The feedback changes how fast the replay weight increases; it neither reverses the weight after a setback nor changes sampling decisions already made this epoch.

**2. Dual-Head Contrastive Critic: Shape representations with future goals and ground values in task rewards**

Each replay transition produces goals for two different purposes. HER may replace its original task goal with a uniformly sampled future achieved goal from the same trajectory, and the reward is recomputed for the resulting task goal. The contrastive branch draws its own future goal independently. It uses a truncated geometric distribution over valid future offsets, with successive offsets weighted by a ratio equal to the discount factor $\gamma$. Nearer futures get more weight, but more distant outcomes can still be sampled. The HER goal and the contrastive positive may coincide, but there is no requirement that they do. The former specifies which goal determines the transition reward; the latter records an outcome reached later after the observed action.

One encoder takes observations and replayed actions, while another is shared by the task goals and contrastive goals. The contrastive head L2-normalizes the observation–action and future-goal vectors; it builds a square matrix of all pairwise dot products within the batch, scaled by a temperature of $0.1$. Diagonal entries are positives and off-diagonal entries are in-batch negatives. Averaging the row-wise and column-wise cross-entropies trains observation–action pairs to retrieve future goals and future goals to retrieve their paired observation–action samples. This branch learns relative reachability in the replayed trajectories rather than predicting the causal consequences of arbitrary actions.

The TD value head concatenates the normalized observation–action vector with the task-goal vector, not the contrastive positive. It uses the recomputed reward and a one-step bootstrap from the target networks to estimate how valuable the action is for the task goal. Bidirectional InfoNCE and TD regression both update the encoders, but contrastive scores do not enter the actor objective directly. Long trajectories thus yield supervision even without frequent rewards, while task rewards still determine which actions are valuable.

**3. TD-Guided Actor Update: Evaluate actions proposed by the current policy**

Actor training reuses observations and task goals from the batch but feeds the TD head the current actor's proposed actions instead of the replayed ones. The objective raises the predicted value and penalizes mean squared action magnitude after normalizing by the action bounds. The critic parameters are fixed during this update, but gradients still pass through the critic with respect to the input action and reach the actor. The actor does not optimize the contrastive score directly. The updated policy collects more exploratory trajectories, adding candidates to the buffer and yielding new success-rate feedback for the curriculum.

### A Worked Example

Consider a turn in a maze. An early trajectory misses its intended goal but crosses several corridors, so its relatively large spread of achieved goals can make it more likely to be replayed. If the sampled transition enters the turn, HER can choose a corridor location reached later as its task goal; the contrastive branch can independently draw a different, nearer location that the agent also reached. The TD head estimates value using the first goal and its reward, while the contrastive head uses the second location for its positive pair. The resulting value guides subsequent actions. If actual exploratory success rises relative to recent history, the next epoch can increase the progress weight faster. This example illustrates the flow, not a recorded experimental trajectory.

### Loss & Training

The critic objective is $L_{\mathrm{critic}}=\alpha_{\mathrm{NCE}} L_{\mathrm{InfoNCE}}+L_{\mathrm{TD}}$, with default $\alpha_{\mathrm{NCE}}=1$. The TD term is the mean squared error against a one-step stop-gradient target. Target actor and critic parameters are updated through Polyak averaging with coefficient $0.95$. Algorithm 2 in the appendix updates the actor with the critic fixed, then updates the critic and both target networks. PointMaze and JaxGCRL stop bootstrapping when the task goal is reached; JaxGCRL also stops at the actual episode end. Continuing Fetch and HandManipulate tasks keep bootstrapping after goal achievement.

Both benchmarks use a batch size of $256$ and a HER relabeling probability of $0.8$. Gymnasium-Robotics uses a base log-growth rate of approximately $0.026$ over $200$ training epochs. JaxGCRL uses a base rate of approximately $0.103$ with epochs corresponding to $50$ evaluation intervals. The JaxGCRL buffer returns contiguous windows rather than entire trajectories; Appendix B explains that scores are computed and normalized over the candidate pool of complete episodes contained in a batch of windows, rather than over the whole buffer.

## Key Experimental Results

### Main Results

The paper evaluates $16$ tasks across two simulated benchmarks, using $4$ independent seeds per task. The rows below select representative results from Tables 1–3 and use the strongest reported baseline for each metric. Final success rates average the last $10$ evaluation epochs in Gymnasium-Robotics and the last $5$ of $50$ evaluations in JaxGCRL. Normalized AUC is the trapezoidal area under the unsmoothed success-rate learning curve divided by the length of the training interval. It captures performance throughout training, not just at the end. Family AUC averages four tasks. The reported dispersion is the standard deviation across seeds, not a significance test.

| Task or family | Metric | ARCPO | Strongest baseline |
|---|---|---:|---|
| PointMaze-Medium | Final success rate | 0.96 ± 0.00 | CRL 0.54 ± 0.10 |
| PointMaze-Large | Final success rate | 0.54 ± 0.02 | CRL 0.43 ± 0.09 |
| FetchSlide | Final success rate | 0.90 ± 0.02 | HER+DDPG 0.75 ± 0.01 |
| HandManipulatePenRotate | Final success rate | 0.33 ± 0.02 | QRL 0.54 ± 0.01 (author reproduction) |
| Fetch | Family AUC | 0.916 | DTGSH 0.786 |
| HandManipulate | Family AUC | 0.651 | CHER 0.615 |
| PointMaze | Family AUC | 0.799 | CRL 0.612 |
| JaxGCRL Pusher-Hard | Final success rate | 0.658 ± 0.018 | TD3+HER 0.586 ± 0.185 |
| JaxGCRL Simple-Big-Maze | Final success rate | 0.941 ± 0.031 | CRL 0.755 ± 0.111 |
| JaxGCRL Pusher-Easy | AUC | 0.706 ± 0.033 | TD3 0.486 ± 0.131 |

On PointMaze-Medium and PointMaze-Large, ARCPO achieved final success rates of 0.96 and 0.54, versus 0.54 and 0.43 for CRL, the strongest baseline on those tasks. The paper's text calls CRL the strongest baseline on every PointMaze task, but the U-Maze row in Table 1 gives HER-EBP 0.93 and CRL 0.69; this note follows the table. The JaxGCRL budget is $50$M environment steps. The appendix notes that PPO, SAC, and TD3 use the environment's dense distance reward in Simple-Big-Maze, while ARCPO and the HER variants use a binary reward and CRL uses no reward. This is not a comparison under identical reward formulations.

### Ablation Study

The following results come from Appendix Table 13. The full model was rerun in the ablation pipeline, so its results should not be mixed with the benchmark table. ARC + DDPG retains the curriculum but uses a standard DDPG critic. HER + Dual-Head Critic retains the critic but switches to uniform HER replay.

| Task | Metric | ARCPO | ARC + DDPG | HER + Dual-Head Critic |
|---|---|---:|---:|---:|
| PointMaze-Large | Final success rate | 0.538 ± 0.021 | 0.054 ± 0.016 | 0.447 ± 0.010 |
| PointMaze-Large | AUC | 0.486 ± 0.010 | 0.057 ± 0.010 | 0.448 ± 0.013 |
| HandBlockRotateXYZ | Final success rate | 0.805 ± 0.011 | 0.669 ± 0.134 | 0.297 ± 0.020 |
| HandBlockRotateXYZ | AUC | 0.526 ± 0.025 | 0.526 ± 0.111 | 0.145 ± 0.013 |

Table 14 keeps the dual-head critic and the initial and maximum weights fixed, replacing the adaptive curriculum with a fixed exponential schedule. Final success under the fixed versus adaptive schedule was 0.454 versus 0.538 on PointMaze-Large and 0.590 versus 0.805 on HandBlockRotateXYZ. This separates feedback about the pace of the shift from the effect of merely increasing the weight during training, but it covers only two tasks and one fixed schedule.

### Key Findings

- The more consequential component depends on the task. Replacing the dual-head critic hurts more on PointMaze-Large, while switching to uniform HER hurts more on HandBlockRotateXYZ. DDPG with the curriculum matches the full model's AUC on the latter task to three decimal places. These results do not give a task-independent ranking of component importance.
- Figure 4 fixes one goal, asks each method's actor for an action at an at-rest observation in the center of each reachable cell, and computes the Spearman rank correlation between the critic signal and negative geodesic distance. On Large, the correlations for ARCPO, CRL, and TD-InfoNCE are 0.904, 0.498, and 0.303. ARCPO records its TD value, while the other two record cosine scores. The diagnostic compares spatial ordering; it does not test Q-value calibration or establish the result for arbitrary goals.
- Appendix Figure 9 varies the contrastive coefficient on two tasks with two seeds. Coefficients $1$ and $10$ perform similarly late in training on PointMaze-Medium, but $10$ learns more slowly on FetchPickAndPlace. The default is an empirical compromise, not a universally optimal value.

## Highlights & Insights

- The current replay weight and its growth rate next epoch are distinct variables. Changing only the latter uses short-term success as feedback without repeatedly shifting the replay distribution back toward exploration after noisy setbacks.
- A single transition can supervise two different goals without forcing them to coincide. This separation can transfer to other sparse-reward control settings with well-defined achieved goals: use observed future pairs to shape the representation, then separately test whether this supervision improves reward-grounded value estimates.

## Limitations & Future Work

- Diversity measures Euclidean spread within a trajectory, while progress uses only the Euclidean distances at its endpoints. Both can overvalue trajectories that backtrack, skirt a wall, or happen to approach the goal. The authors propose learning how much each trajectory actually contributes to policy improvement.
- The replay weight is monotonic. It can increase more slowly but cannot return to a diversity-dominated stage; whether a sudden shift in the goal distribution would call for such a reversal was not tested. In-batch negatives can also include goals from different trajectories that are actually identical or equally reachable.
- The evaluations concern simulated continuous control, not hardware or out-of-distribution generalization. The fixed-goal diagnostic uses only one goal per maze layout. Gains per environment step or training epoch do not imply wall-clock gains, and the contrastive matrix grows quadratically with batch size.

## Related Work & Insights

- **vs CHER / ACDC**: CHER uses a predefined curriculum schedule, while ACDC uses fixed success-rate thresholds. ARCPO sets the pace using quantiles of recent performance on the task, while still prescribing quantile levels and weight limits.
- **vs CRL / TD-InfoNCE**: CRL learns a contrastive signal from future associations in sampled trajectories; TD-InfoNCE recursively bootstraps that kind of objective. ARCPO does not recursively stitch trajectories in its contrastive objective. Bootstrapping takes place in a separate value head grounded in task rewards.

## Rating

- Novelty: 4/5. The main contribution is an online feedback loop connecting replay scheduling and dual-head value learning, rather than a new standalone loss.
- Experimental Thoroughness: 4/5. The paper covers two benchmarks and compares components and schedules, but the sensitivity analyses use few seeds and there is no hardware validation.
- Writing Quality: 4/5. The main text and appendix clarify the feedback timing and division of training roles, but the summary of the strongest baseline does not fully agree with the U-Maze table.
- Value: 4/5. Ablating data selection and action credit assignment separately is a useful way to locate bottlenecks in sparse-reward learning.
