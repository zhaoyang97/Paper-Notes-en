---
title: >-
  [Paper Note] NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models
description: >-
  [AAAI 2027][Multimodal VLM][Spiking visual tower] A parameter-matched recurrent tower retains 95.7% of the original mean benchmark quality with a frozen Qwen3-VL receiver.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Spiking visual tower
  - Selective recurrence
  - FPGA
content_hash: b1c24e4672bfba53
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/neuronspark-vision_parameter-matched_spiking_visual_towers_for_frozen_multimodal/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/neuronspark-vision_parameter-matched_spiking_visual_towers_for_frozen_multimodal/) for clean math rendering, diagrams, and cross-venue search.

# NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.06681](https://arxiv.org/abs/2612.06681)  
**Area**: Multimodal VLM  
**Keywords**: Spiking visual tower, frozen receiver, selective recurrence, state carry, FPGA  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/neuronspark-vision_parameter-matched_spiking_visual_towers_for_frozen_multimodal/](https://en.papernotes.org/AAAI2027/multimodal_vlm/neuronspark-vision_parameter-matched_spiking_visual_towers_for_frozen_multimodal/)  

## TL;DR

NeuronSpark-Vision replaces the Qwen3-VL visual module with a parameter-matched spiking recurrent tower, retains 95.7% of the original scores on average across five image question-answering tasks with the language receiver unchanged, and provides an exact hardware mapping for fixed-threshold subpaths.

## Background & Motivation

The visual tower in a vision-language model (VLM) must not only recognize content but also arrange it into a sequence of visual tokens that the language model already knows how to read. A replacement classifier could learn a new task head, but changing the language receiver, visual token slots, or decoding here would make it hard to tell whether the new tower preserves performance or the downstream model learns to compensate.

Spiking neural networks (SNNs) offer membrane states and sparse events as an alternative to dense attention, but sparse events do not eliminate multiplication from the whole model. Flattening an image in a single direction can also separate nearby regions in the sequence. Reading the membrane at the same depth for every token offers no way to accommodate different visual contexts in text, charts, and natural images.

**Core idea: hold the receiver and ordered visual-token interface fixed, substitute a tower with direction-specific recurrence and content-dependent frame selection at nearly the same deployed parameter count, and verify separately which operations can become event additions without changing their results.**

## Method

### Overall Architecture

Images enter through a 2D patch embedding, while the deployed tower uses a 3D tubelet embedding for its two-frame interface. After local mixing, the visual grid enters independent scans and selective recurrence, followed by adaptive readout within a group-level prefix and fusion in the original coordinates. Normalization, flattening, length matching, and projection produce an ordered visual-token sequence that fills only the visual slots in the prompt. The frozen receiver answers in text with the original answer head and decoding rules. Training uses parameter-semantic fitting, and the path-specific hardware mapping executes the same visual tower rather than post-processing its output.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Visual grid"] --> B["Independent Scans<br/>and Selective Recurrence"]
    B --> C["Adaptive Readout<br/>and Coordinate-Restored Fusion"]
    T["Teacher and answer supervision"] --> D["Parameter-Semantic Fitting"]
    D -.->|Training updates only| B
    C -.->|Deployment implementation| E["Path-Specific Hardware Mapping"]
    C -->|Software output| F["Projected visual tokens<br/>Answer from frozen receiver"]
    E -->|Equivalent output| F
```

### Key Designs

**1. Independent Scans and Selective Recurrence: preserve a separate history for each scan order**

The 2D tower scans forward and backward in row-major and column-major order; the 3D tower uses both orders along each of the time-, height-, and width-major scans. Directions do not share parameters or membrane states, so the same position can receive context from different traversal histories. State resets at the beginning of each example and carries only within that example, including at the two-frame interface. The number of directions $G$ sets the number of parameter and state banks; it is distinct from the recurrent depth $K$ within each bank.

A fixed-parameter parametric leaky integrate-and-fire (PLIF) neuron uses the same subthreshold decay for all inputs. Here, fixed input PLIF outputs instead determine per-channel current, decay, gain, threshold, and readout gating. After incorporating the new current, a channel crossing its threshold emits an event with the current threshold as its payload and subtracts that payload from the membrane state. The projected event is gated and added to a continuous skip path. Proposition 1 identifies an exact fixed-parameter special case: zeroing the input maps for decay, gain, and threshold gives $\beta=1/2$, $\alpha=\log 2$, and $\theta=\theta_{\min}$; rescaling the current projection recovers the corresponding fixed PLIF. This does not establish that the selective neuron can recover every fixed parameterization.

**2. Adaptive Readout and Coordinate-Restored Fusion: separate the selected depth from the executed prefix**

Each direction's selective spiking block and spiking feed-forward network (FFN) have their own normalization, fixed input PLIF, depth predictor, and state. Each predictor selects a step for each token before recurrence. Training computes all $K_{\max}$ steps and uses hard-forward, soft-backward Gumbel selection. At inference, sublayer $r$ materializes only the longest prefix required by the scheduled group, with $i$ and $d$ indexing tokens and directions:

$$
K_a^r=\max_{i,d} k_{i,d}^{r*}.
$$

Within that prefix, each token retrieves its chosen output frame and uses the post-event membrane at the same index to initialize the next token. These are distinct tensors. The spiking FFN concatenates its gate and up projections for one fixed-PLIF traversal, then splits, multiplies, and projects down. The projected readout is centered across channels before it rejoins the token-level residual stream, so the receiver gets no extra tokens. Directional outputs are mapped back onto the same grid and averaged before projection into the outer scan residual. A convolutional FFN then has its own residual. Consequently, fusion combines context at the same visual position rather than unrelated positions that happen to occupy the same index in different scans.

**3. Parameter-Semantic Fitting: route neuron updates by role, not tensor shape**

Muon–Adam–Lion (MAL) groups parameters by their roles in the forward pass. Eligible linear, convolutional, directional, and projector matrices use Muon; normalization, biases, probes, direction logits, and unsupported tensors use Adam; fixed input PLIF thresholds and decay logits use Lion. Stacking the latter by direction makes them two-dimensional but does not make them synaptic matrices. Updates are formed in FP32, stochastically rounded once to BF16 on the device that owns the parameter, and then synchronized. Thresholds have a positive lower bound of $10^{-4}$; decay logits do not share that constraint.

The failure of interest is not a spike in the loss: training loss can fall as synaptic effective rank, neuron-parameter diversity, firing-pattern rank, and selected depth all contract. The paper examines these signals alongside receiver quality to distinguish a decline in token alignment from a collapse of internal computation, rather than judging optimizers from loss alone.

**4. Path-Specific Hardware Mapping: use indexed additions only for fixed event payloads**

A fixed-threshold event is either zero or equal to that channel's threshold. When both the weight and threshold are fixed, the exact product of the two BF16 operands can be stored in advance and accumulated only for active channels, without rounding it to a new BF16 weight. Projections after fixed input PLIF and merged gate/up paths also reuse active support. Events from separate banks that share a destination can be scheduled together without merging their membrane states. Partial sums stay near their output, and hierarchical zero gating skips inactive traffic. Accumulation must still preserve the source event order or use an exact accumulator that matches the software result.

Dynamic thresholds in selective recurrence are different: two events from the same channel may carry different payloads, so both cannot index a single precomputed product. Local convolution, normalization, outer projections, and the convolutional FFN also retain their original arithmetic. The add-only claim therefore applies to particular subpaths, not to the full visual tower or language model.

### A Worked Example

Suppose two adjacent tokens in one direction select steps 2 and 4 and nothing in their scheduled group selects a deeper step. The sublayer executes the 4-step group prefix. It projects the first token's output from step 2 and passes the post-event step-2 membrane to the second token, rather than passing the state at the end of the step-4 prefix. The second token reads its own step-4 output. This explains why mean selected depth is not a count of executed work and why the mechanism is not hard per-token early exit.

### Loss & Training

Stage 1 distills a 2D tower from a frozen SigLIP2-SO400M on 384-pixel inputs for 10,000 updates. The objective aligns pooled, final-token, and intermediate representations as well as across-sample similarities; dimensional adapters used for loss alignment are not deployed. For 3D conversion, each compatible spatial kernel is replicated along time and divided by its temporal extent. Same-shaped tensors and four spatial banks are copied directly; the two new temporal banks use the quantized mean of the four spatial banks. Supplementary Section C audits loading, kernel inflation, bank transfer, and state resets.

Stage 2 trains the 3D tower and projector for 250,000 updates. Gradients flow through the frozen Qwen receiver without updating it. The fixed objective combines token- and sample-weighted answer cross-entropy, candidate discrimination at the first answer position, online output distillation, visual representation alignment, and visual-token relation distillation. Output distillation uses the teacher's top 64 entries and one aggregate tail bucket; the probability of the correct token is floored at $0.05$ and mean-normalized to produce its weight. The paper does not isolate these supervision terms individually. Its controls instead test changes to architecture or updates under the common fitting protocol.

## Key Experimental Results

### Main Results

With the receiver frozen and prompts, decoding, and benchmark splits held fixed, the 576.18M-parameter NeuronSpark-Vision replacement retains 95.7% of the scores of the 576.39M-parameter original module on average across five image question-answering benchmarks. The replacement count includes the 3D tower and projector but excludes the 2D training tower (Table 12). Retention divides the replacement score by the original score within each benchmark and then takes the arithmetic mean across the five ratios; it does not average raw scores from different metrics.

| Benchmark (Table 2) | Metric | Original module | Replacement | Retention |
|---|---|---:|---:|---:|
| ChartQA | Relaxed accuracy (5% tolerance) | 86.2 | 82.7 | 95.9% |
| AI2D | Multiple-choice accuracy | 87.6 | 84.8 | 96.8% |
| OCRBench | Aggregate (/10) | 82.5 | 76.1 | 92.2% |
| DocVQA | Average normalized Levenshtein similarity (ANLS) | 92.1 | 87.7 | 95.2% |
| SQA-IMG | Multiple-choice accuracy | 89.8 | 88.1 | 98.1% |

### Ablation Study

The recurrence-budget sweep changes both the available steps and the selector's readout range. It measures the joint trade-off rather than isolating the selector's efficiency contribution. Throughput covers only the visual tower and is normalized to the one-step configuration.

| Recurrent cap (Table 3) | Mean retention | Relative visual-token throughput |
|---:|---:|---:|
| 1 | 92.8% | 100% |
| 2 | 94.2% | 79% |
| 3 | 95.0% | 66% |
| 4 | 95.7% | 57% |

At 20,000 updates, the full architecture in Table 4 has normalized loss 1.145, compared with 1.530 with shared direction parameters and 1.550 with mean token pooling. These early-fit controls do not establish that the components are irreplaceable after convergence. In the optimizer comparisons of Figures 2–3, mean selected depth at 20,000 updates is 2.76 with full MAL, versus 1.21 and 1.09 with AdamW and Adam. The strongest single-component removal reaches only 1.37.

### Key Findings

- OCRBench has the lowest retention at 92.2%, so the 95.7% average does not erase the cost to fine-grained text recognition. Across 4,096 held-out inputs, Figure 4 reports mean readout depths of 2.30, 2.94, and 3.07 for natural images, charts, and documents, respectively. This does not show that the selector has learned a general measure of task difficulty.
- At 2,048 visual tokens, the VHDL results in Table 5 report 1.57M, 42.24M, and 12.66M cycles for NeuronSpark, Transformer, and Mamba, respectively. Image question-answering examples use 576–1,344 visual tokens, so the long simulated contexts are not measured task workloads and the energy proxy is not measured joules.
- The ALINX VD100 same-board case uses only 2 input and 4 output visual tokens. In Table 7, visual-tower time to first token falls from 33.613 seconds for Transformer to 3.014 seconds for NeuronSpark, with relative energy at 34%. The shared language backbone is excluded, so this is not end-to-end question-answering speedup.

## Highlights & Insights

- Defining receiver compatibility through ordered slots, unchanged decoding, and the deployed parameter budget tests the multimodal interface more directly than standalone spiking classification scores do.
- Separating the selected depth, executed group prefix, and actual updates clarifies a scheduling problem: how to group tokens with different depths without violating state dependencies within a scan.

## Limitations & Future Work

- Evidence is limited to one frozen receiver and the two-frame interface used for image question answering. It does not cover long videos or other receivers. Sufficiency of the selected state, four-step budget, and axial scans are scoped empirical assumptions; only the fixed PLIF special case is proved algebraically.
- An always-last-frame control at the same four-step budget would separate recurrent capacity from adaptive readout. Board measurements should also cover more realistic image question-answering workloads and be reported separately from end-to-end latency.

## Related Work & Insights

- **vs VMamba**: The tower borrows multi-axis scan organization but gives each direction separate spiking state and parameters, with compatibility judged by what the frozen receiver can read. The paper's Mamba hardware ledger is not a receiver-quality comparison.
- **vs Spikformer and Spike-Driven Transformer**: These works show that Transformer-shaped spiking vision models can be trained. This paper instead asks whether a recurrent tower can supply a compatible ordered token sequence to an unchanged multimodal system.

## Rating

- Novelty: 4/5 — Combines spiking recurrence, selected-state carry, and a frozen interface in one controlled replacement setting.
- Experimental Thoroughness: 3/5 — Includes task, early-fit, and hardware controls, but lacks cross-receiver coverage and a capacity-matched selector control.
- Writing Quality: 4/5 — Separates empirical assumptions, the algebraic special case, and the boundary of the hardware arithmetic.
- Value: 4/5 — Provides a practical way to evaluate multimodal tower replacement and audit visual-tower execution.
