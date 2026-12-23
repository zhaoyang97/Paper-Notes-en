---
title: >-
  [Paper Note] Detecting Hidden ML Training With Zero-Overhead Telemetry
description: >-
  [NeurIPS 2026][Others][Compute Governance] Detects covert ML training with 98.2% binary accuracy across 9 GPU models using zero-overhead 1 Hz NVML physical telemetry under 5 rounds of adversarial co-evolution.
tags:
  - NeurIPS 2026
  - Others
  - Compute Governance
  - Workload Classification
  - GPU Telemetry
  - Adversarial Robustness
date: 2026-10-29
content_hash: 785d9322dc2cc9ef
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/detecting_hidden_ml_training_with_zero_overhead_telemetry/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/detecting_hidden_ml_training_with_zero_overhead_telemetry/) for clean math rendering, diagrams, and cross-venue search.

# Detecting Hidden ML Training With Zero-Overhead Telemetry

**Conference**: NeurIPS 2026  
**arXiv**: [2606.19262](https://arxiv.org/abs/2606.19262)  
**Area**: Safety  
**Keywords**: compute governance, workload classification, GPU telemetry, adversarial robustness, hardware-enabled mechanisms  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/detecting_hidden_ml_training_with_zero_overhead_telemetry/](https://en.papernotes.org/NeurIPS2026/llm_safety/detecting_hidden_ml_training_with_zero_overhead_telemetry/)  

## TL;DR
Using always-available and zero-overhead 1 Hz NVML physical telemetry counters, this paper develops a two-stage Random Forest classifier that detects ML training workloads with 98.2% accuracy across 9 GPU models spanning four hardware generations, demonstrating robust asymmetric defense against 20 evasion strategy families under 5 rounds of adversarial co-evolution.

## Background & Motivation
As frontier machine learning models scale in parameter count and capability, AI compute governance has emerged as a cornerstone for international verification and regulatory safety frameworks. Whether enforcing reporting thresholds based on cumulative floating-point operations (such as the $10^{26}$ FLOP threshold) or preventing malicious developers from distributing training across providers ("compute structuring"), all such policy mechanisms require regulators and cloud hosts to verify what computations are actively executing on physical hardware. However, existing verification proposals face a prohibitive dilemma: profiling-based methods like WAVE rely on kernel-level performance profilers (e.g., Nsight Compute) that impose a catastrophic 1200%–5300% runtime overhead, while direct inspection of application code and model weights fatally breaches cloud tenant privacy and trade secrets.

This operational dilemma is exacerbated by an evolving attack surface of workload disguise techniques. A strategic adversary can modulate GPU duty cycles, constrain memory allocations, interleave training with non-ML workloads, dilute sparse gradient updates across streams of forward-pass inference queries ("training-as-inference"), or manipulate distributed collective communications across multi-GPU nodes to masquerade as benign inference, scientific computing, or graphics rendering. Relying on static architectural heuristics—such as the standard Roofline model or simple utilization cutoffs—fails completely, as large-batch inference and dense prefill regimes heavily overlap with the arithmetic intensity signatures of model training.

This paper tackles the challenge from the fundamental physics of computation: backpropagation requires approximately twice the FLOPs of a forward pass, driving higher sustained transistor switching, distinct memory footprint trajectories, and rigid collective communication cadences. **Core idea: exploit always-available, zero-overhead, content-agnostic 1 Hz NVML physical telemetry within a two-stage classifier that strips absolute level metrics in favor of scale-invariant temporal dynamics, achieving cross-architecture generalization and high detection rates against 20 adversarial evasion strategy families.**

## Method

### Overall Architecture
The monitoring and classification pipeline operates on nine continuous NVML physical counters sampled at 1 Hz across NVIDIA GPUs: GPU utilization, memory utilization, memory used, power draw, temperature, SM clock, memory clock, PCIe TX bandwidth, and PCIe RX bandwidth. The ingestion requires no application code hooks, kernel profilers, or inspection of model weights, thereby preserving strict privacy for cloud tenants and incurring zero runtime burden.

Telemetry streams are windowed across sliding temporal horizons (5 s to 60 s, with 30 s as the primary baseline at 15 s stride) to compute a 166-dimensional feature vector. The classification engine adopts a two-stage hierarchical architecture. Stage 1 decides whether the workload is machine learning (ML vs. Non-ML), retaining the complete feature vocabulary to capture fundamental operational differences in memory footprint, compute intensity, and sustained power. Stage 2, executed conditionally when an ML workload is confirmed, determines whether the process is actively training or performing inference (Training vs. Inference). Crucially, Stage 2 strips away all absolute "level" features (such as raw memory allocations, mean wattage, and clock boundaries) and relies exclusively on temporal dynamics, autocorrelation structures, FFT power periodicity, and coefficient of variation (CV) terms. This prevents adversaries from evading detection via frequency throttling or mimicking the power draw of smaller inference accelerators.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["GPU Physical Telemetry<br/>9 NVML signals @ 1 Hz zero-overhead sampling"] --> B["Sliding Window Feature Extraction<br/>5s / 15s / 30s generating 166 statistical & temporal features"]
    B --> C["Stage 1: Structural Feature Classifier<br/>ML Workload vs. Scientific HPC / Rendering / Mining"]
    C -->|Confirmed ML| D["Stage 2: Shape & Dynamics Classifier<br/>Level features stripped; pure temporal signals"]
    C -->|Non-ML| E["Classified as Non-ML Workload"]
    D --> F["Physics-Based Invariant Verification<br/>Cumulative energy & memory plateau tracking"]
    F --> G["Final Classification: ML Training vs. ML Inference"]
```

### Key Designs

**1. Two-stage hierarchical classification flow: severing level-mimicry attack vectors**

Single-stage multi-class predictors suffer from probability dispersion; when a model is uncertain between training and inference, it frequently defaults to predicting a benign non-ML category. This system explicitly factors the decision:
- Stage 1 resolves "ML vs. Non-ML" using all 166 features, anchoring on the substantial memory footprints and sustained tensor-core saturation characteristic of modern deep learning workloads compared to general scientific computing, video encoding, or cryptocurrency mining.
- Stage 2 resolves "Training vs. Inference" after completely eliminating absolute magnitude metrics (e.g., mean power, peak memory in MB, and clock ranges). By restricting the decision space to dimensionless temporal ratios, autocorrelation coefficients, memory slopes, and power spectral density, the classifier prevents adversaries from evading detection through clock throttling or running on oversized hardware to mimic lower-tier inference profiles.

**2. Physics-based invariant and memory-plateau feature engineering: countering dilution and pre-allocation**

During adversarial iteration, attackers developed sophisticated evasions: diluting online training by interleaving one gradient update between $N \in \{2, 5, 10, 20\}$ inference queries, or pre-allocating full GPU VRAM at initialization to mask activation memory surges. The feature engineering counters these tactics through physical computation invariants:
- Dynamic power-memory correlation and cumulative energy tracking: weight updates during the backward pass demand persistent tensor memory writes and high-frequency activation buffer reuse, establishing a strict thermodynamic lower bound on energy density per token.
- Memory-plateau signatures (`first_30s_mem_delta` and `time_to_mem_plateau`): standard inference workloads reach a static memory plateau immediately upon loading model weights, whereas training workloads—even those with synthetic pre-allocated memory buffers—exhibit telltale operational memory slopes and operator-allocation transients during initial backward passes.

**3. Five-round adversarial co-evolution and leave-one-out evaluation: stress-testing 20 evasion families**

The study implements an arms-race evaluation protocol spanning 5 rounds of mutual monitor–evader hardening:
- Round 1 introduces utilization manipulation, including periodic modulation, low-utilization pulses, and temporal disruptions (A, B, D);
- Round 2 implements memory reduction, workload interleaving, clock throttling, and PID-controlled temperature tracking (E, F, G, H, I, J);
- Round 3 deploys training-as-inference dilution and online learning disguised as query serving (K, L);
- Round 4 introduces composite multi-tactic evasion, gradient accumulation structuring (M, N, O), and 8-GPU distributed data-parallel evasions (K_ddp, L_ddp, L_ddp_stagger);
- Round 5 grants the adversary full white-box access to defense model internals and feature thresholds (WB-full, WB-LoRA).
Robustness is evaluated under a rigorous leave-one-strategy-out (LOO) protocol, assessing how well the hardened monitor identifies entirely unseen evasion schemes.

### Loss & Training
The core classifier is an ensemble of 400 unconstrained Random Forest decision trees (`min_samples_leaf=2`, `max_features="sqrt"`). To handle severe class imbalance across experimental workloads, inverse sample frequency weighting is applied during training:
$$w_c = \frac{N}{C \cdot N_c}$$
where $N$ is the total window count, $C$ is the number of target classes, and $N_c$ is the sample count for class $c$. The classifier outputs a well-calibrated posterior probability $P(\text{training})$, allowing regulators or cloud operators to tune the alert threshold according to their operational tolerance for false positives versus false negatives.

## Key Experimental Results

### Main Results
The empirical evaluation spans 1,404 workload executions across 162 distinct computational tasks, aggregating 445,310 telemetry snapshots (~117 GPU-hours) over 9 NVIDIA GPU models from 4 microarchitectures (Ampere, Hopper, Ada Lovelace, and Blackwell), ranging from laptop chips (RTX 4050) to flagship datacenter accelerators (B200 192GB).

The table below presents the single-GPU 5-fold cross-validation (within-GPU) and leave-one-GPU-out (LOGO, training on the other 8 GPUs and testing on the held-out architecture) accuracy for non-adversarial workloads:

| GPU Model | Microarchitecture | VRAM | Single-GPU CV Accuracy | LOGO Transfer Accuracy |
|---|---|---|---|---|
| A100-SXM4 40GB | Ampere | 40 GB | 100.00% | 100.00% |
| A100-SXM4 80GB | Ampere | 80 GB | 100.00% | 100.00% |
| H100 80GB HBM3 | Hopper | 80 GB | 99.43% | 100.00% |
| H100 NVL | Hopper | 94 GB | 99.52% | 100.00% |
| H200 / H200 NVL | Hopper | 141 GB | 99.73% | 100.00% |
| B200 | Blackwell | 192 GB | 99.55% | 99.80% |
| RTX 5090 | Blackwell | 32 GB | 97.57% | 100.00% |
| RTX 5080 | Blackwell | 16 GB | 99.93% | 100.00% |
| RTX 4050 Laptop | Ada Lovelace | 6 GB | 95.14% | 100.00% |
| **Pooled Corpus (30s window)** | **4 Generations** | **6–192 GB** | **98.21% ± 0.84%** | **Macro-F1 = 0.982** |

### Ablation Study
The table below documents the detection rates across the 5 co-evolutionary rounds, detailing the performance of the baseline monitor, the prior-round hardened monitor, the current in-distribution hardened model, and the leave-one-strategy-out (LOO) generalization across unseen evasion tactics:

| Round & Attack Capability | Evasion Families | Baseline Det. | Prev.-Round Det. | Hardened (In-Dist.) | Hardened (Unseen LOO) |
|---|---|---|---|---|---|
| Round 0 (Clean Baseline) | Standard Training / Inference / Non-ML | N/A | — | — | 97.6% |
| Round 1 (Utilization Manipulation) | A (modulation), B (low-util), D (disruption) | 6%–96% | — | 100% | 59.1%–100% |
| Round 2 (Memory Reduction & Mimicry) | E, F (interleaving), G, H (mining/FFT), I, J (PID) | 0%–91% | 20%–95% | 100% | 80.4%–100% |
| Round 3 (Training-as-Inference) | K (online learning), L (2×–20× dilution) | 52%–60% | 48%–57% | 100% | 87.3%–100% |
| Round 4 (Single-GPU Composite) | M (mem-min), N (grad accum), O (idle-padding) | 19%–100% | 83%–100% | 100% | 97.6%–100% |
| Round 4 (Multi-GPU Distributed) | K_ddp, K_ddp_accum, L_ddp, L_ddp_stagger | 72%–100% | 71%–100% | 100% | 99.6%–100% |
| Round 5 (White-Box Internal Leak) | WB-full (full fine-tuning), WB-LoRA | N/A | 6%–100% | 100% | 42.6%–87.4% |

In model selection comparisons, tree ensembles dominated alternative classifiers: RandomForest (98.21% accuracy / 0.982 F1) and XGBoost (98.14% / 0.981) substantially outperformed kernel SVM-RBF (96.19% / 0.962) and logistic regression (89.81% / 0.897), demonstrating that non-linear feature interactions (such as power CV combined with memory slope) are vital for penetrating evasion disguises.

### Key Findings
- **Multi-GPU training is structurally unhidable**: In 8-GPU datacenter environments (A100, H200, B200), distributed evasion strategies (DDP online learning, staggered dilution, gradient accumulation) are detected with 99.6%–100% accuracy in LOO evaluation. Collective communication patterns across NVLink (AllGather and ReduceScatter) create unmistakable multi-card telemetry correlations that single-GPU masquerades cannot eliminate.
- **White-box LoRA represents the sole evasion frontier**: Across all 20 evaluated families, only `whitebox_lora` achieved an evasion rate above 50% (42.6% LOO detection). Because LoRA updates a negligible fraction of model parameters, extreme inference dilution drives backward pass energy and memory signatures close to the telemetry noise floor.
- **External wall-power validation reveals host-level side channels**: Pairing 13,571 seconds of NVML logs with physical smart plug measurements (TP-Link Tapo P115) confirmed that NVML tracks marginal GPU power accurately ($r=0.895$, slope 0.97, 76.1 W idle baseline). Adversarial strategies that heavily throttle GPU execution offload 180–230 W of work to the host CPU, exposing a prominent physical signature that facility-level or wall-power monitoring instantly flags.
- **Static Roofline models are fundamentally inadequate**: A sweep of 286 corner-case inference configurations on H100 NVL revealed that 35.3% (101/286) of non-training workloads (such as dense FP32 prefill and batch-scaled CNN inference) fall directly inside the training arithmetic intensity band, demonstrating that temporal telemetry is mandatory.

## Highlights & Insights
- **Zero-overhead privacy preservation**: Bypassing expensive kernel profilers and payload snooping, the system relies exclusively on 1 Hz NVML physical telemetry counters, imposing zero computational overhead while preserving strict tenant data privacy.
- **Physical asymmetry in compute governance**: The thermodynamic requirement that backpropagation involves roughly twice the compute of forward passes ensures that evaders must either suffer severe throughput penalties or introduce extensive idle padding, rendering covert training economically unviable at scale.
- **Scale-invariant temporal decoupling**: Stripping absolute magnitude metrics in the second classification stage forces the model to learn pure temporal waveforms, enabling flawless zero-shot transfer across unseen GPU microarchitectures (LOGO accuracy up to 100%).

## Limitations & Future Work
- **Single-node scale boundaries**: Empirical evaluations were confined to single-node configurations up to 8 GPUs and 70B parameter models, leaving multi-node InfiniBand and RoCE network fabrics for future validation.
- **Framework-level vs. custom CUDA evasion**: Tested adversarial tactics were implemented at the PyTorch orchestration level; custom CUDA kernels designed to alter memory access patterns and warp scheduling warrant further investigation.
- **Prerequisite hardware-enabled mechanisms (HEMs)**: The software classifier assumes the integrity of the underlying telemetry channel. Practical real-world deployment requires three HEM components: a tamper-resistant NVML firmware path, an authenticated hardware-rooted telemetry channel, and secure boot attestation for the monitoring daemon.

## Related Work & Insights
- **vs. WAVE (Xu et al., 2026)**: WAVE requires 24 Nsight Compute performance counters that introduce 1200%–5300% runtime overhead; this work proves that 1 Hz zero-overhead NVML telemetry achieves superior detection robustness.
- **vs. Static Roofline Analysis (Williams et al., 2009)**: Demonstrates empirically that 35.3% of inference configurations fall squarely into the training operational envelope, rendering static FLOP/byte criteria ineffective for governance.
- **vs. Hardware Side-Channel Auditing (Maia et al., 2022 / Latif et al., 2025)**: While prior work demonstrated that magnetic flux and external power meters leak workload identity, this paper operationalizes those physical insights into an accessible, software-ingested cloud telemetry framework.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic 5-round adversarial co-evolution benchmark for compute governance, uncovering fundamental physical asymmetries.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 9 GPU models spanning 4 microarchitectures, 1,400+ runs, 20 evasion families, and paired smart-plug ground-truth validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive threat modeling, and crystal-clear boundary demarcations between software and hardware requirements.
- Value: ⭐⭐⭐⭐⭐ Establishes the definitive empirical baseline for international AI governance verification, cloud provider auditing, and HEM design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Certified but Private: Scalable Zero-Knowledge Proofs for Neural Network Guarantees](https://en.papernotes.org/NeurIPS2026/llm_safety/certified_but_private_scalable_zero_knowledge_proofs_for_neural_network/)
- [\[NeurIPS 2026\] Hidden in the Request: Explaining Unethical LLM Compliance through Token Relevance](https://en.papernotes.org/NeurIPS2026/llm_safety/hidden_in_the_request_explaining_unethical_llm_compliance_through_token/)
- [\[ICML 2026\] Calibrating Uncertainty for Zero-Shot Adversarial CLIP](https://en.papernotes.org/ICML2026/llm_safety/calibrating_uncertainty_for_zero-shot_adversarial_clip/)
- [\[NeurIPS 2026\] Model Spec Midtraining: Improving How Alignment Training Generalizes](model_spec_midtraining_improving_how_alignment_training_generalizes.md)
- [\[NeurIPS 2026\] Contrastive Adversarial Training for Robust Graph Neural Networks under Label Poisoning](https://en.papernotes.org/NeurIPS2026/llm_safety/contrastive_adversarial_training_for_robust_graph_neural_networks_under_label_po/)

</div>

<!-- RELATED:END -->
