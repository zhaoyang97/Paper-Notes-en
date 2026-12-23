---
title: >-
  [Paper Note] What Should an Embodied Policy Model Remember? Learning Policy-Sufficient Memory for Non-Markovian Robotic Control
description: >-
  [AAAI 2027][Robotics & Embodied AI][Policy-Sufficient Memory] A fixed-capacity memory trained through action prediction raises Mem-0's average success rate on RMBench simulation from 39.2% to 48.2%.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Bimanual Manipulation
  - Policy-Sufficient Memory
  - Partial Observability
content_hash: b28b3402f654db94
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/what_should_an_embodied_policy_model_remember_learning_policy-sufficient_memory_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/what_should_an_embodied_policy_model_remember_learning_policy-sufficient_memory_/) for clean math rendering, diagrams, and cross-venue search.

# What Should an Embodied Policy Model Remember? Learning Policy-Sufficient Memory for Non-Markovian Robotic Control

**Conference**: AAAI 2027 (acceptance as reported by the authors only)  
**arXiv**: [2612.05151](https://arxiv.org/abs/2612.05151)  
**Code**: [https://github.com/VDIGPKU/PSM](https://github.com/VDIGPKU/PSM)  
**Area**: Robotics  
**Keywords**: bimanual manipulation, policy-sufficient memory, partial observability, imitation learning  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/what_should_an_embodied_policy_model_remember_learning_policy-sufficient_memory_/](https://en.papernotes.org/AAAI2027/robotics/what_should_an_embodied_policy_model_remember_learning_policy-sufficient_memory_/)  

## TL;DR

Policy-Sufficient Memory (PSM) trains a fixed-capacity set of online memory slots through action prediction, raising average success in RMBench simulation from 5.8% to 26.6% for Diffusion Policy and from 39.2% to 48.2% for Mem-0, and raising Mem-0's real-world average from 19.2% to 27.5%.

## Background & Motivation

Returning a block to its original position might seem to require only a clear view of the table. But once the robot picks it up, the current image may no longer reveal where it came from. Two histories can yield the same observation while requiring different next actions. This is the paper's sense of non-Markovian control: one observation does not contain all the information the decision requires. Action chunking can predict a coherent sequence without necessarily choosing the right destination, and stacking recent frames loses the cue once the original placement leaves the window.

Keeping the entire episode makes storage grow with the history, while retrieval requires a record to look back through. A fixed-length state, on the other hand, cannot simply blend every change together: the starting position should survive several steps, while obsolete subtask progress should be replaced. The problem is both what evidence to extract from the current input and how that evidence should change the existing state.

**Core Idea: Rather than reconstructing the past, use expert actions to train a fixed-capacity state to retain the history that helps predict current and later actions.**

## Method

### Overall Architecture

The base policy first encodes the current observation and instruction. Query-Based Event Abstraction extracts candidate evidence, and Slot–Event Matching uses the previous slots to select evidence for each slot. Operator-Gated Updates blend prior contents with new evidence, and Memory-Conditioned Action Decoding uses the updated memory together with current encoder features to output robot actions. Each episode starts from the same learnable empty memory; only the updated memory carries over between steps, and expert action supervision is used only at training time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Z["Current encoder features"] --> E["Query-Based<br/>Event Abstraction"]
    E --> S["Slot–Event Matching"]
    P["Previous memory"] --> S
    S --> G["Operator-Gated Updates"]
    P --> G
    Z -->|global summary| G
    G -->|updated memory| D["Memory-Conditioned<br/>Action Decoding"]
    Z -->|current representation| D
    D --> A["Predicted action"]
    A -.-> L["Training only: loss against expert action"]
```

### Key Designs

**1. Query-Based Event Abstraction: select potentially useful evidence from perception**

The encoder emits multimodal tokens for the current observation and instruction, not labeled events. PSM reuses the same learned queries at each step and extracts a fixed number of event tokens through cross-attention. The encoder tokens supply both keys and values. The query parameters are shared over the episode, but the result depends on the input, so a query can respond to similar cues at different times. Event tokens are candidates for a memory update, not human-defined events with explicit boundaries or names, and they do not become persistent memory directly.

**2. Slot–Event Matching: use existing memory to route new evidence**

A second cross-attention layer uses each previous memory slot as a query and the current event tokens as keys and values. Each slot receives an event summary of the same width as the slot for the next update; events are not assigned exclusively to individual slots. The first layer asks what evidence the input offers; the second asks which of that evidence relates to what each slot already holds. Different slots can thus read different summaries based on their histories without each scanning all the encoder tokens.

**3. Operator-Gated Updates: distinguish retention, replacement, accumulation, and reset**

The model scores current encoder tokens and uses softmax-weighted pooling to form a global summary. For each slot, the gate receives that summary together with the old slot and its event summary. The global summary gives the gate current context beyond the slot-specific evidence. An affine transform followed by softmax yields four nonnegative weights that sum to 1. The actual update is a mixture, not a hard choice:

$$
m_{t,j}=\lambda^{\mathrm{keep}}_{t,j}m_{t-1,j}+\lambda^{\mathrm{write}}_{t,j}c_{t,j}+\lambda^{\mathrm{acc}}_{t,j}(m_{t-1,j}+c_{t,j})+\lambda^{\mathrm{forget}}_{t,j}m_{\phi,j}.
$$

Here $c_{t,j}$ is the current event summary and $m_{\phi,j}$ is the learnable empty slot for slot $j$, used both at episode initialization and as the forget operator's reset target. Keep carries early cues past irrelevant steps; write replaces obsolete information; accumulate adds new evidence to the old state; forget returns a slot toward a learned default rather than forcing it to zero. The mixture is differentiable, but the accumulate candidate is itself a sum, so fixed capacity does not imply bounded state magnitude.

**4. Memory-Conditioned Action Decoding: let history complement the present observation**

The base policy constructs its usual decoder input from current encoder features, and the action decoder also receives the newly updated memory. The current representation can still provide immediate control information while memory supplies cues no longer visible. The paper uses “sufficient” as an operational goal: the conditioned policy should approximate the action distribution of an expert with access to the causal history. It neither proves statistical sufficiency of the slots nor requires them to recover past observations. Persistent memory has a shape independent of episode length; this does not establish constant latency or training cost for the entire policy.

### A Worked Example

In Put Back Block, the robot can initially see the block's original position. Event abstraction can extract evidence about that position, slot–event matching can supply the corresponding summary, and the gate can write it into memory. After pickup, the keep operator can preserve the cue even if the current view alone no longer reveals where the block started. During return, the decoder sees the current block and arm state and receives the retained position information. This illustrates the data flow; it does not mean the authors verified that a particular slot encodes coordinates.

### Loss & Training

Training uses expert demonstrations and unrolls memory in temporal order along complete episodes, shuffling across devices by episode rather than independently sampling short chunks. The objective averages the base action loss over all demonstration time steps; for instance, Diffusion Policy retains its denoising objective. Gradients through the within-episode updates jointly train the base policy, event queries, gate, and empty memory, with no task-specific memory labels or reconstruction objective. At deployment, updates use only the previous memory and current input, without expert actions or an external retrieval bank of demonstrations.

The setup uses 32 memory slots and 16 event queries, with slots and event tokens both 2048-dimensional. Persistent memory holds 65536 scalars per episode; separately, the module adds 110M model parameters. Simulation training uses 50 demonstrations per task. Both base policies are trained jointly with PSM, so the results do not demonstrate drop-in gains on unchanged checkpoints.

## Key Experimental Results

### Main Results

The table pairs average success rates from Tables 1 and 3 of the paper. Simulation uses 100 runs with distinct random seeds per task; real-world evaluation uses 40 trials per task and independently trains on 50 physical demonstrations per task. Gains are absolute percentage points, not relative percentages.

| Setting | Base policy | Base success rate | With PSM | Gain (pp) |
|---|---|---:|---:|---:|
| RMBench simulation (9-task mean) | Diffusion Policy | 5.8% | 26.6% | +20.8 |
| RMBench simulation (9-task mean) | Mem-0 | 39.2% | 48.2% | +9.0 |
| AgileX PiPER hardware (3-task mean) | Mem-0 | 19.2% | 27.5% | +8.3 |

PSM improved Diffusion Policy on all nine simulation tasks. Mem-0+PSM achieved the highest overall mean among the evaluated methods and led on six tasks. Table 1 marks only two Mem-0 baselines as reproduced (Rearrange Blocks and Blocks Ranking Try); the remaining baseline results follow RMBench. The physical tasks involved returning, rearranging, and covering blocks. The results support gains in these settings, not direct comparison of absolute simulation and hardware success rates.

### Ablation Study

Table 2 of the paper ablates PSM with Mem-0 on Put Back Block, Swap Blocks, and Battery Try. The paper's reported drops agree with calculations using unrounded task means; subtracting the displayed means can differ by 0.1 percentage points.

| Config | Put Back Block | Swap Blocks | Battery Try | Mean success rate | Drop (pp) |
|---|---:|---:|---:|---:|---:|
| Mem-0 (base policy) | 90% | 67% | 28% | 61.7% | 12.7 |
| Full PSM | 100% | 88% | 35% | 74.3% | — |
| Fixed empty-memory initialization | 94% | 80% | 33% | 69.0% | 5.3 |
| Without event abstraction | 96% | 78% | 36% | 70.0% | 4.3 |
| Accumulate only | 91% | 73% | 30% | 64.7% | 9.7 |
| Without the accumulate operator | 96% | 83% | 33% | 70.7% | 3.6 |

### Key Findings

- Accumulate-only updates reduced average success on the three tasks from 74.3% to 64.7%, whereas removing accumulation alone yielded 70.7%. This supports letting the policy choose among update behaviors rather than attributing the gains to accumulation alone. Removing event abstraction did not hurt every task: Battery Try reached 36% versus 35% for full PSM.
- Successful rollouts in Figure 4 show that tasks with a single persistent cue often write early and then keep it. When intermediate states change, write peaks often occur near subtask transitions. These observations cover successful rollouts only and do not establish that the gate changes caused success.
- Failed rollouts showed insufficient grasp or placement precision as well as incorrect subtask instructions from the high-level planner. Low-level actions can fail even with the right cue in memory, and retaining an incorrect instruction does not repair planning.

## Highlights & Insights

- Event abstraction and slot routing serve different roles: compress the current perception first, then use each slot's existing contents to read new evidence. Unlike writing an entire frame or one common summary to all slots, this lets the same frame supply different information to different slots.
- A learnable empty slot is both an initial state and a reset target, giving a concrete implementation to forgetting episode-specific evidence and returning toward a default. Gate traces can aid diagnosis, but their weights describe candidate updates, not semantic labels for memory contents.

## Limitations & Future Work

- The findings cover RMBench and one bimanual hardware platform; the best real-world average is still only 27.5%. This note relies on the cached main text; no separate appendix or replication was verified.
- A fixed slot count guarantees storage size does not increase with episode length, not that the policy retains correct cues as episodes grow arbitrarily long. One follow-up would vary the delay between a cue and the action that needs it while holding task difficulty fixed.
- Comparisons with standard gated recurrent baselines at a matched parameter budget, along with separate controls for high-level instructions and low-level execution, could distinguish the effects of capacity and update rules from those of other policy components.

## Related Work & Insights

- **vs Diffusion Policy**: Diffusion Policy generates actions with conditional diffusion. PSM preserves that objective and adds an online-updated history condition. The paired results suggest that generating coherent motions and recalling which cue to act on are distinct problems in this evaluation.
- **vs MemER**: MemER retrieves from retained experiences, leaving explicit records available for later reference. PSM instead relies on a fixed-capacity latent state within the current episode and does not consult an external experience bank, but it cannot retrieve details discarded by compression on demand.

## Rating

- Novelty: 4/5 — Combines event abstraction and explicit candidate slot updates under robot action supervision.
- Experimental Thoroughness: 4/5 — Covers two base policies, component ablations, and physical comparisons, though deployment coverage is narrow.
- Writing Quality: 4/5 — Clearly describes data flow, operators, and failure types; observations of gate behavior should be kept separate from causal claims.
- Value: 4/5 — Provides a testable way to improve memory-dependent manipulation without storing a growing interaction history.
