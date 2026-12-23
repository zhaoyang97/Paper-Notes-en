---
title: >-
  [Paper Note] Learn to Drive, Then Drive to Learn: Re-Querying World-Model Experts for One Closed-Loop Policy
description: >-
  [AAAI 2027][Autonomous Driving][Policy Distillation] Wander re-queries recurrent experts on student-driven trajectories, improving closed-loop success across five CARLA tasks.
tags:
  - AAAI 2027
  - Autonomous Driving
  - Closed-Loop Driving
  - World Models
  - Policy Distillation
content_hash: c8f6fdc825c57cf8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/autonomous_driving/learn_to_drive_then_drive_to_learn_re-querying_world-model_experts_for_one_close/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/autonomous_driving/learn_to_drive_then_drive_to_learn_re-querying_world-model_experts_for_one_close/) for clean math rendering, diagrams, and cross-venue search.

# Learn to Drive, Then Drive to Learn: Re-Querying World-Model Experts for One Closed-Loop Policy

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.11204](https://arxiv.org/abs/2612.11204)  
**Code**: [https://github.com/ZyhNoPanic/Wander](https://github.com/ZyhNoPanic/Wander)  
**Area**: Autonomous Driving  
**Keywords**: closed-loop driving, world models, policy distillation, mixture of experts, distribution shift  
**Web**: [https://en.papernotes.org/AAAI2027/autonomous_driving/learn_to_drive_then_drive_to_learn_re-querying_world-model_experts_for_one_close/](https://en.papernotes.org/AAAI2027/autonomous_driving/learn_to_drive_then_drive_to_learn_re-querying_world-model_experts_for_one_close/)  

## TL;DR

Wander distills multiple recurrent world-model experts into one closed-loop driving policy, then re-queries them on states the student actually visits, raising mean success from 76.8% to 90.4% across five CARLA tasks.

## Background & Motivation

Driving planners such as UniAD and SparseDrive can learn decisions from offline expert trajectories, but driving is not a sequence of predictions on fixed examples: the current steering and acceleration change the lane geometry and traffic observed next. Even small errors can move the student, after several steps, into a relative position rarely seen in demonstrations. The offline data then provide neither the action to take nor the expert's relative preferences among feasible alternatives.

Direct online training exposes the final policy to these states, but signals such as collisions and timeouts often arrive late, making sparse-reward exploration costly across different traffic interactions. A Dreamer-style world model can imagine multistep trajectories in latent space to train queryable scenario experts. Those recurrent experts, however, specialize in separate scenarios and depend on action histories, so they cannot directly serve as one controller that needs no scenario identifier.

**Core idea**: let world-model experts handle exploration, let a unified student make closed-loop decisions, and re-query the experts using the student's actual action history when it leaves the demonstration distribution.

## Method

### Overall Architecture

Wander trains in three stages: structured world-model experts, a road-conditioned student, and closed-loop relabeling. Experts and student share privileged bird's-eye view (BEV) semantics, ego-motion inputs, and a discrete joint acceleration-and-steering action space. At inference, the unified student produces an action distribution from a bounded history; deterministic evaluation takes its most probable action.
Road geometry and route constrain surrounding traffic, but traffic does not change them at the environment level. This one-way prior shapes expert latent dynamics, student routing, and which modules stay frozen during adaptation. Only the student is retained at deployment; it does not query teachers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Scenario simulation and privileged BEV"] --> A["Structured World-Model<br/>Experts"]
    A -->|Offline rollouts and per-frame soft labels| B["Road-Conditioned Student"]
    B -->|Student actions drive simulation| C["Closed-Loop Relabeling"]
    A -.->|Experts track states and label| C
    C -.->|Relabeled data update student| B
    H["Inference: bounded observation history"] --> B
    B -->|Inference| O["Discrete acceleration and steering"]
```

### Key Designs

**1. Structured World-Model Experts: road context constrains traffic dynamics**

Each scenario gets its own Dreamer-style expert. A single-branch recurrent state-space model (RSSM) mixes route, road, and traffic in one latent state, making it hard to enforce that agent motion remains conditioned on the road across imagined steps. Wander splits the BEV into road and agent channels, encodes them separately, and gives ego-motion inputs to both expert encoders. Each branch maintains a deterministic recurrent state and a stochastic latent variable, rather than merely decoding a common state through separate heads.

At each step the road branch advances from its previous state and the last executed action. It extracts the current road context and supplies it to the agent branch's deterministic transition; there is no connection feeding agent state back into the road branch. An action can still change the road representation in ego coordinates without changing the underlying geometry. With real observations each branch uses its posterior; in latent imagination it uses its prior, still updating road before agents.

Branch-specific decoders reconstruct the respective BEV channels, while the reward and continuation heads, actor, and critic use the joint latent state. The branches need not reconstruct each other, yet both can inform decisions. Once trained, an expert can both drive and return a full discrete action distribution for a given recurrent state.

**2. Road-Conditioned Student: turn several experts into one inference policy**

The student does not inherit expert recurrent states. Instead, it separately encodes road and agent information over a bounded observation window; unlike in the experts, ego-motion vectors enter only the student agent branch. Causal cross-attention lets agent tokens read current and past road tokens without exposing future information. Road context has a second path: a causal road summary is detached from the gradient, projected, and added to the routed token before the gate selects Top-K mixture-of-experts (MoE) feed-forward modules.

The MoE modules are conditional compute units within the student, not the scenario-specific world-model experts. Stopping the gradient through the routing summary prevents router gradients from directly changing the road representation; offline action distillation can still train that representation through cross-attention. Routing some feed-forward capacity by road and route context is meant to reduce cross-scenario interference, not to classify scenarios explicitly at inference time.

Offline replay preserves the entire expert action distribution at each step, allowing the student to learn the relative preferences among alternatives even if it fails to match the top action. The road branch also predicts the route channel eight steps ahead and uses scenario labels for contrastive learning on pooled road representations. Scenario labels, teacher labels, future route targets, and both auxiliary heads are absent at inference.

**3. Closed-Loop Relabeling: keep recurrent experts aligned to the student's actual prefix**

On-policy distillation (OPD) starts from the offline student, gathers batches of simulator trajectories controlled by that student, and asks the matching scenario expert to supply an action distribution at each step. The expert first updates its RSSM with the student's actual previous action and current observation, then emits a soft label from a latent state consistent with the trajectory prefix.
If the expert instead advanced with the action it would have chosen, the latent dynamics would follow a different trajectory and no longer match the observed step. Querying the expert does not transfer simulator control; the resulting data capture the student's deviations rather than a different trajectory corrected by the teacher.

Relabeled student trajectories are the main component of adaptation replay. Adaptation freezes the road branch, agent encoder, and MoE gate, while updating the trainable parts of the Transformer backbone, MoE feed-forward experts, and action decoder. The authors assume that closed-loop shift primarily affects interaction states rather than road geometry, so the offline road features and routing are preserved while downstream interaction processing and decisions can change.

### A Worked Example

Consider a roundabout: if the offline student drifts slightly sideways over several steps after entering, its current lane position may no longer match the expert demonstration. The student stays in control during collection. The corresponding expert reads the current BEV and updates its latent state with the actual previous student action. It returns preferences over the discrete actions for this prefix, rather than retrieving the action from the same time index in a demonstration.

During adaptation the student learns that new distribution, then collects the next batch under the updated policy. In final evaluation the student still decides from its bounded history, without querying the roundabout expert. This example illustrates the mechanism; it is not an additional single-vehicle experiment reported by the paper.

### Loss & Training

Expert world-model training includes branch-specific reconstruction, joint reward and continuation prediction, and separate prior/posterior KL regularization for each branch. The dynamics term stops the posterior gradient, while the representation term stops the prior gradient; both have a free-bits floor. The expert policy then trains with actor-critic optimization on joint latent states during imagination.

Offline student training matches the teacher with a per-timestep, temperature-scaled forward KL, weighted by the temperature squared. The action-group KL matches probability mass after pooling discrete actions into deceleration, keep, and acceleration groups, with more weight on deceleration and keep. MoE load balancing, route prediction, and road contrastive learning provide additional losses.

OPD retains forward KL and the action-group KL, but caps the per-step action KL to limit gradients from sharp labels on extreme student-induced states. Specifically, it uses $\min(D_{\mathrm{KL}}(\pi_E\|\pi_S),\kappa_{\mathrm{OPD}})$ instead of the uncapped action KL; the separate action-group term is not subject to this cap.

## Key Experimental Results

### Main Results

All methods use the same privileged BEV decision inputs and discrete action space on the CarDreamer benchmark in CARLA. An episode succeeds if the ego vehicle reaches its goal without collision, lane departure, or timeout. Values from Tables 1–2 are percentages, reported as mean ± sample standard deviation over three random seeds, with 100 deterministic evaluation episodes per task and seed. The scenario experts are task-specific references, not an external SOTA comparison.

| Task | Scenario Expert | Offline Student | Continued Offline Distillation | OPD (9 Rounds) |
|---|---:|---:|---:|---:|
| Right Turn | 99.7 ± 0.6 | 91.0 ± 3.0 | 88.3 ± 2.5 | 95.3 ± 1.2 |
| Overtake | 98.5 ± 1.4 | 85.0 ± 1.0 | 90.3 ± 1.2 | 98.7 ± 1.5 |
| Lane Merge | 95.3 ± 1.5 | 56.3 ± 8.1 | 66.0 ± 3.5 | 86.3 ± 3.1 |
| Roundabout | 97.5 ± 2.3 | 81.7 ± 4.5 | 26.3 ± 10.2 | 87.7 ± 3.5 |
| Left Turn | 98.6 ± 0.6 | 70.0 ± 2.6 | 71.3 ± 4.6 | 84.0 ± 2.0 |
| Mean | 97.9 ± 0.5 | 76.8 ± 1.0 | 68.5 ± 4.0 | 90.4 ± 1.0 |

Across five CARLA roadway tasks, nine rounds of closed-loop relabeling raised the unified student's mean success from 76.8% to 90.4%, while update-matched continued offline distillation reached only 68.5%. The nine rounds used about 0.88 million simulator steps, about 15% of the total for expert training; this does not show that the full pipeline saves 85% relative to other systems.

### Ablation Study

Table 3 keeps per-frame soft labels enabled and removes one student component at a time. The values below are mean pre-OPD success rates across five tasks. The cumulative ablations in Figure 7 also vary supervision density and should not be conflated with these individual removals.

| Config | Mean Success (%) | Change vs. Full Model (Percentage Points) |
|---|---:|---:|
| Full Model | 76.8 ± 1.0 | 0.0 |
| Without Route Prediction | 75.1 ± 1.5 | −1.7 |
| Without Road-Conditioned Routing | 73.9 ± 1.5 | −2.9 |
| DenseFFN in Place of MoE | 72.3 ± 0.8 | −4.5 |
| Without Road Contrastive Objective (InfoNCE) | 71.5 ± 0.4 | −5.3 |
| Without Road–Agent Split | 70.6 ± 2.0 | −6.2 |

Giving the base student per-frame supervision alone reaches 67.5 ± 2.9%. In the sparse-supervision sequence of Figure 7, adding the split, MoE, and contrastive objective did not initially improve performance. The architectural gains therefore need to be interpreted together with supervision density, not as unconditional gains from each module.

### Key Findings

- **Lane merging and roundabouts expose different weaknesses.** The largest OPD gain over the offline student is 30.0 percentage points on merging; the largest gain over continued offline distillation is 61.4 points on roundabouts. The authors attribute the latter to the long horizon and sustained curvature, which allow small errors to accumulate; this was not isolated as a causal factor.
- **Soft labels do not win on every task.** Hard-label behavior cloning has a slightly higher mean than the offline soft-label student on four tasks in Table 1, but gets 40.0% versus 81.7% on roundabouts. In a separate one-round analysis, adaptation from hard labels loses 20.1 points, while the soft-label pipeline gains 4.6 points; those changes should not be combined with the nine-round endpoint.
- **New expert data are not the same as visiting student states.** Fresh expert replay and noise-injected expert replay (DART) reach 60.1% and 64.0% in a separate one-round evaluation, both below the corresponding offline starting point of 73.1%. They are not nine-round, budget-matched controls.
- **Expert curves show efficiency gains, not uniform dominance.** In Figure 5 the structured expert learns higher returns earlier than the capacity-matched single RSSM on right turn, overtaking, merging, and left turn, and catches up later on roundabouts. Roundabouts also show the clearest final-return advantage of one-way road conditioning over bidirectional updates.

## Highlights & Insights

- **The teacher's history must also match.** For a recurrent expert, the same view need not denote the same decision state. Preserving the student's actual actions means querying an expert that has tracked this particular trajectory throughout.
- **A shared training prior replaces inference-time teacher dispatch.** The road prior spans latent imagination, internal student routing, and adaptation freezes, while deployment needs neither task IDs nor teacher latent states. The simpler deployment interface does not remove the cost of expert training and repeated simulation.
- **Continued training is an informative control.** More updates on fixed replay do not provide supervision for the deviations the student encounters. Matching update counts tests the value of changing the data more directly than comparing the pre- and post-adaptation checkpoints alone.

## Limitations & Future Work

- The experiments cover five relatively independent simulated tasks, privileged semantic BEV, and discrete actions. Longer mixed routes, continuous control, and sensor errors would change the problem; the results do not guarantee real-road safety.
- Adaptation requires the corresponding scenario expert to give useful labels on deviating states. The expert-takeover test is a separate diagnostic, not part of the deployed policy; if the labels are biased, student data alone cannot correct the teacher's judgment.
- The main text provides no real-road or cross-perception evidence. This note is limited to the cached main text; supplementary material was not independently verified. Future work could compare freezing strategies at matched simulator budgets or test teacher selection on mixed routes with ambiguous scenario boundaries. The authors also suggest combining teacher relabeling with closed-loop rewards.

## Related Work & Insights

- **vs Think2Drive**: Both learn driving behavior through latent imagination, but Wander uses recurrent world-model policies as training-time teachers and delegates final control to a student that carries no world-model state.
- **vs Learning by Cheating / Roach**: Those methods can also query teachers on student states but primarily transfer privileged information to sensor-based policies. Wander's teachers and student share privileged BEV; its challenge is to consolidate several recurrent experts and align each queried expert to the student's action history.
- **vs DAgger**: Both seek corrections on learner-induced states. Wander also advances the recurrent teacher state and uses action distributions rather than individual actions to retain teacher preferences.

## Rating

- Novelty: 4/5. Combining structured experts with recurrent state tracking clarifies a condition for on-policy relabeling.
- Experimental Thoroughness: 4/5. The study includes per-task results, supervision and architecture ablations, and an update-matched control, but deployment inputs and task coverage are narrow.
- Writing Quality: 4/5. The roles and timing of the three stages are clear; the comparison table's footnote is needed to distinguish one-round and nine-round results.
- Value: 4/5. Relevant when several simulator experts are available and the aim is to train one closed-loop driving policy.
