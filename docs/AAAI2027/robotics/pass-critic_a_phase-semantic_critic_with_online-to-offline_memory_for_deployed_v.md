---
title: >-
  [Paper Note] Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies
description: >-
  [AAAI 2027][Robotics & Embodied AI][Vision-Language-Action] Pass-Critic verifies action chunks against task progress and reuses experience from earlier episodes of the same manipulation task.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Vision-Language-Action
  - Test-Time Selection
  - Dual Memory
content_hash: c8c9253d89910998
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/pass-critic_a_phase-semantic_critic_with_online-to-offline_memory_for_deployed_v/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/pass-critic_a_phase-semantic_critic_with_online-to-offline_memory_for_deployed_v/) for clean math rendering, diagrams, and cross-venue search.

# Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies

**Conference**: AAAI 2027 (acceptance stated by the authors in the preprint; not independently verified)  
**arXiv**: [2612.05317](https://arxiv.org/abs/2612.05317)  
**Code**: [https://github.com/dreamkeeperhu/Pass-Critic](https://github.com/dreamkeeperhu/Pass-Critic)  
**Area**: Robotics  
**Keywords**: vision-language-action policy, robot manipulation, phase semantics, test-time selection, Dual Memory  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/pass-critic_a_phase-semantic_critic_with_online-to-offline_memory_for_deployed_v/](https://en.papernotes.org/AAAI2027/robotics/pass-critic_a_phase-semantic_critic_with_online-to-offline_memory_for_deployed_v/)  

## TL;DR

Pass-Critic verifies action chunks from a frozen vision-language-action (VLA) policy against the current manipulation phase, uses a calibrated gate to decide when to override the default, and reuses execution experience through Dual Memory; on RoboTwin 2.0 the memory-off controller beats greedy decoding by 15.0 percentage points, and memory adds 2.1 points in a separate matched sequential study.

## Background & Motivation

Long-horizon manipulation often goes wrong not because a low-level action is missing, but because it is executed at the wrong time. A robot may know how to place a mug inside a microwave, but should not attempt it while the door is shut, nor repeat the action once the mug is inside. A single decode gives the controller no alternatives, yet choosing the highest-scoring candidate from several draws can displace an already good default. Scalar values from V-GPS and pairwise preferences from VLA-ATTC can express which candidate to favor, but do not directly say whether a proposal should be deferred, skipped, or redrawn.

The second problem emerges between episodes: correcting a decision at one stage usually does not inform the next episode. The authors aim to keep the existing policy weights fixed without letting the deployed controller read simulator success labels or try out candidates. **Core Idea**: classify candidates against the current task phase, override the default only when the evidence is strong enough, and store observed progress as experience that can be retrieved at the same phase.

## Method

### Overall Architecture

At deployment, the progress frontier turns the current RGB observation and task description into a stage cue. The frozen policy uses it to decode one default action chunk, the anchor, and several stochastic challengers. The four-way verdict checks whether each proposal fits the current phase, and calibrated override and recovery selects one chunk to execute open-loop until the next decision point. Dual Memory records self-assessed outcomes and informs proposal generation and verdicts in later episodes of the same task; offline counterfactual supervision is used only for training and calibration before deployment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["RGB observation and task description"] --> P["Progress Frontier"]
    P --> G["Frozen policy proposes chunks"]
    G --> V["Four-Way Verdict"]
    P --> V
    V --> D["Calibrated Override and Recovery"]
    D -->|Empty admitted set: bounded redraw| G
    D --> X["Execute chunk and observe outcome"]
    X --> M["Dual Memory"]
    M -->|Later episodes: seed-family bias| G
    M -->|Later episodes: alignment features| V
    T["Before deployment: offline counterfactual supervision"] -.->|Train| V
    T -.->|Calibrate| D
```

### Key Designs

**1. Progress Frontier: prerequisites determine what can be done now**

For each task, Qwen3-4B-Instruct-2507 converts the public task description into a directed acyclic graph (DAG), which is checked against a reference graph. Each node represents a manipulation stage with a visually checkable completion predicate, and each edge encodes a prerequisite. The graph is not regenerated at deployment. A lightweight progress estimator identifies completed nodes using current RGB, differences between CLIP features of the current view and the first frame of the episode, and the task and stage descriptions.

Let $S_t$ be the set of completed nodes and $\mathrm{pa}(v)$ the immediate predecessors of node $v$. The progress frontier is:

$$
z_t = \{v \in V : v \notin S_t,\ \mathrm{pa}(v) \subseteq S_t\}.
$$

Independent stages can enter the frontier together, rather than being forced into a single sequence. A short progress clause conditions the frozen policy's candidate generation, while the same frontier gives the critic and memory a common stage reference. The main experiments start with $K=8$ candidates: one saved default decode and seven challengers with independently sampled noise. The greedy reference uses a single decode.

**2. Four-Way Verdict: determine timing before feasibility**

Pass-Critic predicts whether a candidate targets a completed stage, the current frontier, or a future stage. Its feasibility head then tests whether candidates targeting the frontier can achieve the intended transition. A candidate for a completed stage is Redundant, and one for a future stage is Premature; a frontier candidate is Infeasible if it cannot realize the transition and Progressing if it can. A chunk can move from Premature to Progressing to Redundant as the task advances without a single coordinate changing.

The shared MLP takes 416 dimensions: 40 for graph state, 64 for the instruction, 128 for candidate-conditioned image features, 160 for the chunk and its candidate-set context, and 24 for memory alignment. Instead of sharing a single pooled image vector across candidates, it pools image tokens using a query derived from the action summary and frontier. All features are available before execution. The rank and recovery-risk heads add decision signals without replacing the phase and feasibility judgments.

**3. Calibrated Override and Recovery: rejecting an override does not always trigger a retry**

A challenger is admitted only if it is judged Progressing, has sufficient confidence, and stays within the predicted recovery-risk limit. If the set is nonempty, the best admitted challenger replaces the default chunk only when it beats the anchor by more than the calibrated margin. The test is $s_{k^*}-s_0>\hat{\tau}$, not simply whether the challenger has the top score. If an admitted challenger fails the margin test, the controller keeps the anchor directly.

Only an empty admitted set triggers recovery. The controller sums posterior mass across candidates for each of Premature, Redundant, and Infeasible. The dominant verdict determines whether to re-establish a prerequisite and defer the target, refresh the frontier and suppress a stale action, or resample. The controller appends the corresponding instruction to the progress-conditioned prompt, redraws challengers, and checks them again for at most two rounds before falling back to the saved anchor if no override is accepted. It cannot reset, fork, or probe the environment to preview candidates and cannot read the environment's episode-success signal. Resampling is not a trial execution.

**4. Dual Memory: reuse same-phase self-assessments in evaluation and sampling**

The online buffer writes one record per decision: the frontier stage, the executed candidate's noise seed family, an action summary, the verdict and its posteriors, and the self-assessed outcome. Self-assessment uses changes in the frontier inferred from the next observation by the stage predicates and critic, not environment-verified episode success. At episode end, records are deduplicated by stage and seed family, weighted by outcome, and consolidated into a bounded offline store. Each task starts with an empty store.

Later episodes filter the store by stage and keep up to four records by cosine similarity between action summaries. A retrieval-alignment feature tells the critic how the current candidate agrees with prior decisions. Generation bias reweights seed families and can trigger recovery earlier at stages with repeated failures. Memory text does not enter the policy prompt, and neither policy nor critic weights change. Disabling memory zeros the alignment feature and restores uniform seed-family weights.

### A Worked Example

Figure 1 shows a microwave door closing unexpectedly. With the door shut, placing the mug is Premature, while opening the door is Progressing (illustrated confidence 0.84). The confidence describes the verdict; it does not bypass the risk and margin tests. Once the door opens, the next observation can move mug placement onto the frontier; after placement, the same target becomes Redundant. The opening decision and its self-assessed progress can be retrieved in later episodes of the same task. The illustrated 0.84 is neither a global threshold nor a benchmark statistic.

### Loss & Training

The critic is a three-layer GELU MLP of width 256, trained with a listwise ranking loss and phase, feasibility, and recovery-risk losses. Predicate transitions supply phase and feasibility targets, and offline counterfactual executions supply ranking and risk targets. Synthetic perturbations add hard examples with similar low-level action statistics. No such labels are generated at test time. Training and evaluation tasks are disjoint, except that CALVIN uses the scene-disjoint ABC→D protocol without claiming that recurring task semantics are disjoint.

Calibration defines regression as an episode the anchor would complete but the override causes to fail. The largest margin associated with a harmful override is the episode's offline harm score; a quantile threshold is chosen using 300 held-out episodes and target risk $\alpha=0.10$. Proposition 1 in Appendix B controls the marginal probability of this joint regression event for the memory-off override channel on the calibration distribution, under conditions including exchangeability and threshold monotonicity. It is not the same risk bound conditional on anchor success, nor a guarantee for recovery, memory, or new tasks.

## Key Experimental Results

### Main Results

The table retains the frozen-base comparisons from Table 1 and the separate RoboTwin 2.0 memory experiment in Table 4. Selection starts at $K=8$ and greedy decoding uses $K=1$. CALVIN Len-5 is the fraction of chains that complete all five subtasks in order; mean chain length is the number completed consecutively from the start, averaged over chains.

| Benchmark and protocol | Metric | Reference | Pass-Critic (memory off, with recovery) | With Dual Memory |
|---|---|---:|---:|---:|
| RoboTwin 2.0 Rep10, 200 paired episodes | Success rate | 43.5% (greedy) | 58.5% | Not applicable |
| RoboTwin 2.0 Rep10, 1,000 sequential episodes | Success rate | 59.0% (matched memory-off controller) | 59.0% | 61.1% |
| LIBERO-10, 200 episodes | Success rate | 93.0% (greedy) | 97.5% | 98.0% |
| CALVIN ABC→D, 1,200 chains | Mean chain length (Len-5) | 3.65 (55.0%) | 4.08 (66.0%) | 4.12 (67.0%) |
| ManiSkill3, SFT base, 200 episodes | Success rate | 55.0% (greedy) | 62.0% | 63.5% |
| ManiSkill3, RL-FT base, 200 episodes | Success rate | 80.0% (greedy) | 86.0% | 87.0% |

Over the 200 paired RoboTwin 2.0 episodes, Pass-Critic raises the frozen policy's success rate from 43.5% to 58.5%. V-GPS + anchor reaches 52.5% and the privileged best-of-K diagnostic reaches 67.5% in that protocol; the latter can probe the simulator and is not a deployable baseline. The 59.0% and 61.1% results belong to the same sequential protocol. The 58.5% result is not the baseline for 61.1%.

### Ablation Study

The following contrasts are from Tables 2 and 4. The first five readout variants in the paired ablation share the calibration design and risk target, with thresholds calibrated separately per readout. The sequential memory controls match episodes, seeds, and candidate budgets.

| RoboTwin 2.0 protocol | Config | Success rate |
|---|---|---:|
| 200 paired episodes | Scalar / binary phase readout | 49.5% / 51.5% |
| 200 paired episodes | Four-way without phase relation / without feasibility | 49.0% / 50.5% |
| 200 paired episodes | Four-way verdict, calibrated gate, no recovery | 56.5% |
| 200 paired episodes | Add blind resampling / add verdict-routed recovery | 57.0% / 58.5% |
| 1,000 sequential episodes | Memory off / shuffled phase–verdict–outcome associations | 59.0% / 59.1% |
| 1,000 sequential episodes | Retrieval alignment only / generation bias only | 60.3% / 59.8% |
| 1,000 sequential episodes | Dual Memory, both pathways enabled | 61.1% |

### Key Findings

- **Semantics and gating complement each other.** With calibrated gating, the four-way verdict beats the scalar output by 7.0 percentage points. The output-by-gate interaction is +5.0 points (95% CI [+1.2, +8.7], $p=0.0015$, Table S17). In Figure 4, the CALVIN advantage over random selection rises from +2 points at Len-1 to +11 at Len-4, then drops to +8 at Len-5, so it is not monotonic.
- **The measured recovery gain depends on evaluation size.** In the 200-episode comparison, verdict routing beats blind resampling by 1.5 points ($p=0.508$). In the extended 1,600-episode comparison, 58.3% versus 56.6% yields a 1.7-point difference ($p=0.0013$, Table S22). The two tests use different sample sizes, and the significant one should not replace the other in the account of the evidence.
- **Memory helps when records still align with phase and outcome.** Both pathways together add 2.1 points over the matched memory-off controller (95% CI [+0.4, +3.7], $p=0.0154$), with gains on 8 of 10 tasks. In the offline audit, positive self-assessment rates for success-reaching and non-success-reaching candidates are 0.966 and 0.345, a gap of $\Delta=0.621$. Shuffling the associations shrinks the gap to 0.0002 and returns success close to the memory-off level (Table S20).

## Highlights & Insights

- Separating phase from feasibility is useful beyond interpretability: off-phase candidates never enter the ranking, and distinct rejection reasons lead to distinct responses. This makes it possible to measure the value of the semantic readout while holding the candidates fixed.
- Saving the anchor separates finding a better-looking candidate from having enough evidence to replace the default. With a strong base policy, preventing bad substitutions may be more valuable than drawing more candidates.
- Dual Memory distinguishes observed local progress from final task success. This interface is useful for repeated tasks, but a comparable system should first test whether self-assessments predict outcomes rather than start by increasing storage capacity.

## Limitations & Future Work

- The selector can work only with chunks the frozen policy proposes. The sampling ceiling in Appendix B explains diminishing returns: extra independent challengers improve the chance of finding a success-reaching option but cannot help at states where the proposal distribution offers none. Memory is limited to the proposals reachable under the available prompts and seed families.
- The progress estimator achieves 86.3% exact frontier match on 2,000 held-out examples. Its errors can change admission as well as what gets written to and retrieved from memory. Future work could test whether deferring memory writes at uncertain stages reduces the accumulation of unreliable records.
- Quantitative results come from simulation. The two real dual-arm recoveries in Figure 5 do not establish systematic hardware robustness, and memory accumulation was tested only within the same task. Predefined hardware disturbance tests, metrics stratified by time since cold start, and cross-task controls could evaluate these limits separately.

## Related Work & Insights

- **vs V-GPS / VLA-ATTC**: They mainly select candidates through scalar values or pairwise preferences. Pass-Critic adds task-phase verdicts and recovery routing, but requires a task graph, a progress estimator, and offline supervision.
- **vs Reflexion / Voyager**: Textual reflections and skill libraries primarily aid subsequent generation. Here the records describe concrete decisions indexed by manipulation phase; they inform verdicts and bias seed-family sampling without inserting memory text into the policy prompt.
- **vs RLinf-VLA**: Reinforcement learning fine-tuning changes the base weights. Pass-Critic freezes those weights at deployment and intervenes only through selection and resampling. The ManiSkill3 RL-FT result shows the approaches can be combined, not that selection replaces training.

## Rating

- Novelty: 4/5. Phase semantics, selective override, and deployment experience share a control interface distinct from a single scorer.
- Experimental Thoroughness: 4/5. Four benchmarks and paired controls address the central claims, but hardware evidence is qualitative.
- Writing Quality: 4/5. The main text and appendix distinguish controller mechanics, statistical evidence, and theory; the protocol footnote in Table 1 still needs close reading.
- Value: 4/5. The paper offers an auditable test-time selection method for existing VLAs and makes the limits of proposal coverage and self-assessment quality explicit.
