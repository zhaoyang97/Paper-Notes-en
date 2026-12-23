---
title: >-
  [Paper Note] Di-BM: Distribution-Guided Expert Specialization for Multi-Task Behavior Models
description: >-
  [AAAI 2027][Robotics & Embodied AI][Diffusion Policy] Di-BM learns expert preferences over observations to allocate demonstrations during training and route robot actions at inference time.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Multi-Task Manipulation
  - Imitation Learning
  - Diffusion Policy
  - Mixture of Experts
  - Energy-Based Models
content_hash: 888904fad8827e10
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/di-bm_distribution-guided_expert_specialization_for_multi-task_behavior_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/di-bm_distribution-guided_expert_specialization_for_multi-task_behavior_models/) for clean math rendering, diagrams, and cross-venue search.

# Di-BM: Distribution-Guided Expert Specialization for Multi-Task Behavior Models

**Conference**: AAAI 2027 (acceptance reported by the authors)  
**arXiv**: [2601.12397](https://arxiv.org/abs/2601.12397)  
**Code**: [https://github.com/robotnav-bot/Di-BM](https://github.com/robotnav-bot/Di-BM)  
**Area**: Robotics  
**Keywords**: multi-task manipulation, imitation learning, diffusion policy, mixture of experts, energy-based models  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/di-bm_distribution-guided_expert_specialization_for_multi-task_behavior_models/](https://en.papernotes.org/AAAI2027/robotics/di-bm_distribution-guided_expert_specialization_for_multi-task_behavior_models/)  

## TL;DR

Di-BM uses diffusion experts’ denoising errors on demonstrations to learn which observations each expert prefers, reuses those preferences for training assignment and inference-time routing, and reaches best reported average success rates of 0.76 on RoboTwin 2.0 and 0.86 in real-world multi-task manipulation.

## Background & Motivation

Multi-task behavior cloning aims to share actions that recur across demonstrations, such as a gripper approaching different objects, without losing task-specific details, such as precise alignment before contact. A single diffusion policy can represent a multimodal action distribution, but heterogeneous demonstrations may still interfere when they all compete for the same capacity. A mixture of experts (MoE) gives parts of the policy separate parameters; the remaining challenge is to find compatible training samples for each expert.

SDP uses a task-specific router for different phases of the same task. MoDE routes by diffusion noise level, organizing the denoising process rather than the phases the robot is in. A discriminative gate can change its choice with the observation, but it does not explicitly maintain a distribution over the demonstrations each expert should learn from.

**Core idea**: learn each expert’s preferences over observations and use those preferences both to draw demonstrations during training and to select the expert that generates an action at inference time.

## Method

### Overall Architecture

A shared encoder processes visual input, a language instruction, and the current robot pose. Observation Preference Modeling turns the features into distributions over observations for individual experts. During training, Expert Data Assignment draws demonstrations from those distributions to update the Diffusion Action Experts. The experts also report denoising errors on demonstrations that were not filtered by preference, providing a signal for the next preference update. At deployment, Bayes Routing selects an expert for the current observation, and that expert generates the robot action without consulting the demonstration buffers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    O["Observation → shared encoder"] --> P["Observation<br/>Preference Modeling"]
    P -->|Training only| S["Expert Data Assignment"]
    P -->|Inference only| R["Bayes Routing"]
    S -->|Buffer minibatch| D["Diffusion Action Experts"]
    R -->|Keep selected expert fixed| D
    O -->|Observation conditioning| D
    D -.->|Training: candidate-batch error| P
    D -->|Inference| A["Robot action"]
```

### Key Designs

**1. Observation Preference Modeling: normalize across observations rather than experts**

The gating network assigns a negative-energy score to each observation–expert pair. For a given expert, exponentiating the scores and normalizing across a batch of candidate observations drawn uniformly from the empirical distribution gives its sampling weights. Resampling the candidate batch each iteration avoids building the preferences around a fixed candidate pool. The comparison is between observations for a particular expert, not between unnormalized expert scores for a single observation. Because normalizers differ by expert, identical raw scores for the current observation need not yield identical calibrated preferences.

Three factors shape these preferences. A low denoising error makes an example more attractive to the expert. If the fixed routing posterior already favors another expert, the current expert is discouraged from putting weight on that example. The entropy term prevents preferences from concentrating too heavily on a handful of easy examples. The original objective constrains the observation marginal of the mixture via KL divergence; it does not require each expert to cover the full dataset. An expert can therefore focus on a particular phase without the mixture as a whole neglecting large parts of the data.

**2. Expert Data Assignment: use current preferences to change which demonstrations are seen next**

Each iteration starts with a uniform draw of observation–action pairs from the training set. Each expert draws demonstrations from that common batch according to its own distribution, adds them to its buffer, then draws a minibatch from the buffer for training. A task label does not irrevocably hand an entire trajectory to one expert, nor does the method keep only one winner per example: multiple experts may sample the same observation according to their respective weights. The buffer puts newly assigned examples alongside earlier assignments, so an update is not restricted to the examples the gate has just selected.

**3. Bayes Routing: infer expert choice from preferences over observations**

At deployment, a new observation is scored using fixed training-set normalizers. The resulting observation preferences give a posterior over experts:

$$
\pi(e\mid o)=\frac{\pi(o\mid e)\pi(e)}{\sum_{e'}\pi(o\mid e')\pi(e')}.
$$

The paper uses a uniform expert prior. Rather than averaging actions across experts, the deployed policy chooses the expert with the highest posterior and uses it for all denoising steps of the current action. The choice can change when a new observation arrives. A trajectory can therefore pass through multiple experts, but a single action generation does not switch experts when the diffusion noise level changes.

**4. Diffusion Action Experts: share the backbone and specialize selected layers**

Di-BM inserts MoE layers into a shared denoising backbone. The CNN variant replaces one-fourth of the UNet convolutional layers, while the Transformer variant inserts MoE layers into each feed-forward network. During training, the model predicts the noise added to a demonstrated action; it need not generate a full robot trajectory to estimate an expert’s suitability for an example. At inference time, the selected expert and shared backbone progressively turn Gaussian noise into a robot action. Which expert specializes where depends on how well it fits actions in different observation regions, not on manually assigned skill labels such as grasping or alignment.

### A Worked Example

Consider the mouse-pushing trajectory in Figure 3. The real-world CNN model routes among 5 experts: the authors observe that Expert 0 often dominates during gripper approach or retraction, while Expert 1 is more active during gripper-to-mouse or mouse-to-camera alignment. Following Algorithm 2, the router evaluates all 5 experts when a new observation arrives, then uses one for all 16 denoising steps of the current action. These expert IDs describe patterns in the trajectories shown, not stages hard-coded into a controller or a guaranteed sequence for every mouse-pushing trial.

### Loss & Training

The two training paths use different samples. The action experts minimize mean squared noise-prediction error on samples from their respective buffers. The preference model uses the unfiltered candidate batch, weighting the competence estimate, routing-posterior term, and entropy term by the expert’s normalized observation preferences. The competence estimate and routing posterior are both given stop-gradient in the preference update: the first informs preference learning without directly training the action branch, and the second avoids differentiating through a changing mixture posterior within that update. The supplement interprets fixing the previous posterior as minimizing an upper bound that is tight at the start of the update.

The joint loss adds both objectives, scaling the preference term by $\gamma$ and controlling KL regularization with $\beta$. Table 6 lists $\beta=0.01$ for simulation and $\beta=0.003$ for real-world runs; both use $\gamma=100$, AdamW, and 50 training diffusion steps. Inference uses 10 denoising steps in simulation and 16 on the robot. The main text reports a real-world batch size of 128, whereas Table 6 lists candidate batch size $B$ as 128 for the real-world CNN and 256 for the real-world Transformer. These reports should be kept distinct when reproducing the experiments.

## Key Experimental Results

### Main Results

Simulation evaluation uses the same 8 RoboTwin 2.0 tasks as training, with 50 training trajectories and 100 test trials per task. The Nova5 evaluation uses the same 9 tasks as real-world training, with 20 test trials per task and about 24 hours of total training demonstrations. The table gives reported average success rates (0–1) and changes in percentage points. Real-world comparisons use corresponding backbone baselines, not external state-of-the-art records.

| Dataset / Setting | Metric | Ours | Comparator | Gain |
|---|---|---:|---|---:|
| RoboTwin 2.0 (Table 1) | Average success rate | 0.76 | DP-Large: 0.62 | +14 percentage points |
| Real-world CNN (Table 3) | Average success rate | 0.86 | DP-C: 0.50 | +36 percentage points |
| Real-world Transformer (Table 3) | Average success rate | 0.72 | DP-T: 0.36 | +36 percentage points |

Di-BM averages 0.76 across the 8 RoboTwin 2.0 manipulation tasks, ahead of the equally sized 140M-parameter DP-Large at 0.62. A higher average does not mean winning on every task: opening the drawer falls from 1.00 to 0.95 in the real-world CNN comparison, while rearranging the cup stays at 0.20 in the real-world Transformer comparison.

### Ablation Study

The real-world routing comparison uses the CNN variant (Table 4), while the simulation sweep changes only the KL coefficient (Table 2). Each reports average success over its own task set; differences between real-world and simulation scores do not measure a module’s contribution.

| Config | Average Success Rate | Note |
|---|---:|---|
| Real-world Di-BM | 0.86 | Full model |
| Real-world Task-Routing MoE | 0.72 | Assigns demonstrations by task category |
| Real-world Learned-Routing MoE | 0.58 | Discriminative gate, load-balancing loss, full training data |
| Simulation $\beta=0.001$ / $0.01$ | 0.23 / 0.76 | Smaller coefficient and best coefficient in the sweep |
| Simulation $\beta=0.1$ / $1$ / $10$ | 0.59 / 0.60 / 0.63 | All below the best result, but not monotonically decreasing |

### Key Findings

- The real-world comparison shows that MoE layers alone do not match the full policy, but it changes both sample assignment and the gating objective. It does not isolate the contributions of buffering, energy-based parameterization, or individual regularization terms.
- The authors interpret the drop at very low $\beta$ as experts avoiding difficult examples, and suggest that a larger $\beta$ can weaken specialization. Table 2 establishes sensitivity to the coefficient but does not directly validate the explanation by measuring coverage of difficult examples.
- Post-training uses 300 demonstrations per novel task and fine-tunes with 20%, 50%, or 100% of them. In Table 5, with 20% of the data, Di-BM scores 1.00 for folding a towel from bottom to top versus 0.60 for pretrained Learned-Routing MoE, and 0.40 for sweeping rubbish versus 0.00 for all three comparators. For picking up a stirrer and then stirring, however, all four methods score 0.00. The gains depend on the task.

## Highlights & Insights

- Replacing “pick an expert for this sample” with “draw samples for this expert” makes it possible to examine separately what each expert sees in training and when it is used at deployment. Bayes’ rule relates the two, but they normalize along different axes.
- Figure 3 shows dominant experts changing across manipulation phases, and the feature projection in supplementary Figure 5 retains partial overlap. This fits the observations better than interpreting experts as fixed task IDs, but the visualizations do not establish that the experts have acquired independently callable skills.
- To test whether specialization really transfers, one could align approach, contact, and retraction phases across tasks and compare expert assignments and action errors. Seeing the same expert in two tasks is not enough to distinguish shared motion patterns from shared appearance.

## Limitations & Future Work

- The number of experts is fixed in advance, and gains at the scale of larger vision-language-action models remain unverified. The authors propose adding or refining experts as data complexity increases.
- The primary results evaluate the training task set. Post-training covers only 3 real-world tasks and requires new demonstrations, so it is not zero-shot generalization. The parameter-matched simulation comparison does not substitute for tests across random seeds or robot platforms.
- The fixed normalizers come from the training set, and deployment uses a hard expert choice. Future work could test whether environmental changes distort posterior rankings and whether near-ties produce frequent switching. The paper does not report these tests.

## Related Work & Insights

- **vs SDP and MoDE**: SDP uses task-specific routers, whereas MoDE routes by diffusion noise level. Di-BM assigns demonstrations and routes experts by observation, allowing the policy to distinguish phases within a task at the cost of learning and normalizing preference distributions.
- **vs Di-SkilL and IMC**: Di-SkilL uses reinforcement learning to train motion primitives with energy-based context distributions. IMC weights demonstrations using expert action likelihoods and trains a separate inference gate. Di-BM uses denoising errors from experts inside a shared diffusion backbone to estimate competence and derives its inference gate directly from the training preferences.

## Rating

- Novelty: 4/5. The contribution combines distribution-based curriculum assignment and inference-time routing in one diffusion policy rather than introducing MoE itself.
- Experimental Thoroughness: 4/5. The paper includes a parameter-matched comparator, simulation, real-world evaluation, and low-data fine-tuning, but only partially isolates the routing components.
- Writing Quality: 4/5. The algorithms and variational bound can be read together, but the two accounts of the real-world candidate batch size do not fully agree.
- Value: 4/5. The method makes multi-task specialization inspectable, though deployment robustness and scaling gains remain open.
