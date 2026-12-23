---
title: >-
  [Paper Note] Tracing Agentic Failure from the Flow of Success
description: >-
  [NeurIPS 2026][LLM Agent][Failure Attribution] Proposes Oat, an unsupervised failure attribution framework using Neural Controlled Differential Equations (Neural CDEs) to model the continuous dynamics of successful trajectories and pinpoint failure-contributing steps in milliseconds with zero LLM inference cost.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Failure Attribution
  - One-Class Learning
  - Neural CDE
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/tracing_agentic_failure_from_the_flow_of_success/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/tracing_agentic_failure_from_the_flow_of_success/) for clean math rendering, diagrams, and cross-venue search.

# Tracing Agentic Failure from the Flow of Success

**Conference**: NeurIPS 2026  
**arXiv**: [2607.12747](https://arxiv.org/abs/2607.12747)  
**OpenReview**: [https://openreview.net/forum?id=dPFKov09YE](https://openreview.net/forum?id=dPFKov09YE)  
**Code**: [https://github.com/deeplearning-wisc/OAT](https://github.com/deeplearning-wisc/OAT)  
**Area**: LLM Agent  
**Keywords**: failure attribution, agentic systems, one-class learning, neural controlled differential equations, anomaly detection  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/tracing_agentic_failure_from_the_flow_of_success/](https://en.papernotes.org/NeurIPS2026/llm_agent/tracing_agentic_failure_from_the_flow_of_success/)  

## TL;DR
To tackle the long-horizon diagnostic bottleneck in LLM-based agentic systems, this paper introduces Oat, an unsupervised failure attribution method based on Neural Controlled Differential Equations (Neural CDEs) that trains exclusively on successful trajectories to characterize normal latent dynamics, localizing failure-contributing steps at inference time in milliseconds without frontier LLM queries.

## Background & Motivation
As LLM-based multi-agent systems are increasingly deployed in high-stakes, long-horizon domains such as software engineering and scientific discovery, their vulnerabilities in multi-step planning, tool invocations, and environmental feedback have become acute. When an agent trajectory spanning dozens or hundreds of interactions ultimately fails, determining exactly which step or sequence of steps triggered the breakdown is crucial for debugging, auditing, and alignment. However, manual inspection of a single long trajectory can take hours of expert effort. Existing automated failure attribution pipelines fall into two main paradigms: prompting frontier LLMs, which incurs prohibitive latency and token costs while achieving below 15% localization accuracy on challenging benchmarks; or reinforcement learning / supervised post-training, which relies heavily on dense, step-level error annotations across failure trajectories.

This reality exposes a fundamental tension: collecting fine-grained, step-level failure annotations is extraordinarily expensive and inherently ambiguous due to compounding multi-step errors and the absence of an oracle rectification operator in complex environments; meanwhile, querying frontier reasoning models during production deployment creates an unsustainable computational and financial bottleneck. In contrast, any running agentic system continuously generates successful trajectories as a natural, zero-cost byproduct of routine operation, entirely free of step-level annotation burdens.

This paper's angle of attack is to break away from the conventional mindset of training classifiers on explicit failure modes, reframing failure attribution as an unsupervised one-class learning problem in latent representation space: rather than fitting diverse, noisy failure symptoms, the model learns the continuous, goal-directed dynamical patterns governing successful trajectories. **Core idea: formulate unsupervised failure attribution as a one-class dynamical reconstruction task driven by Neural Controlled Differential Equations (Neural CDEs), modeling the continuous latent flow of successful trajectories, adaptively suppressing out-of-distribution control perturbations via a gated path, and identifying failure-contributing steps at inference time via dynamical reconstruction anomalies.**

## Method

### Overall Architecture
Oat conceptualizes agentic execution as a continuous dynamical process in a high-dimensional representation space. Given a user query and a sequence of step-level actions, Oat first extracts hidden representations from a frozen LLM and applies PCA projection, treating the discrete sequence of step representations as irregular observations sampled along an underlying continuous path. During training, Oat utilizes exclusively unannotated successful trajectories, fitting a natural cubic spline to construct a continuous control path and training a lightweight MLP-parameterized Neural Controlled Differential Equation (Neural CDE) to capture the smooth temporal flow from the initial query to the goal state. At inference time, given an unannotated failure trajectory, Oat reconstructs the expected successful path and computes per-step Euclidean reconstruction errors as anomaly scores. Finally, it outputs the set of failure-contributing steps using either a Top-$k$ selection or an adaptive threshold derived from Conformal Prediction with rigorous finite-sample coverage guarantees.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Trajectory<br/>User query Q and step action sequence"] --> B["Step Representation Extraction<br/>LLM hidden state mean-pooling + PCA projection"]
    B --> C["Continuous Trajectory Modeling<br/>Cubic spline control path X(u) and Neural CDE"]
    C --> D["Gated Control Path<br/>Gating network q suppressing OOD derivative spikes"]
    D --> E["Step-Level Anomaly Detection<br/>Reconstruction error + Top-k / Conformal Prediction"]
    E --> F["Attributed Error Steps<br/>Pinpointed root causes and propagated errors"]
```

### Key Designs

**1. Continuous Trajectory Modeling: lifting discrete multi-step interactions to continuous controlled dynamics**
Discrete-time architectures (such as RNNs or Transformers) treat agent actions as isolated sequential tokens, failing to capture the underlying continuous, goal-directed dynamical trends; meanwhile, conventional Neural Ordinary Differential Equations (Neural ODEs) govern latent evolution solely via the initial query condition, establishing a rigid, deterministic vector field that cannot accommodate the multi-modal valid paths inherent to agentic problem-solving. Oat adopts Neural Controlled Differential Equations (Neural CDEs). It first maps discrete execution steps $t \in \{0, 1, \dots, T_\tau\}$ monotonically onto the unit interval $u \in [0, 1]$ with $u_t = t / T_\tau$, and fits a natural cubic spline over discrete observations $(h_t, u_t)$ to build a continuous control path $X(u) \in \mathbb{R}^{d_h+1}$. The continuous latent state $z(u)$ is continuously driven by the derivative of this control path:
$$z(u) = z(0) + \int_0^u f(v, z(v); \theta_f) \frac{\mathrm{d}X(v)}{\mathrm{d}v} \, \mathrm{d}v$$
where the initial latent state $z(0) = g_2(h_Q; \theta_{g_2})$ is linearly projected from the query embedding, and vector field $f$ is parameterized by a lightweight 3-layer MLP with hidden dimension 64. By mapping the latent state back to representation space $\hat{h}(u) = g_1(z(u); \theta_{g_1})$, Oat minimizes the mean squared reconstruction error across successful trajectories $\mathcal{D}_{\text{succ}}$. Because the latent state is continuously modulated by the local rate of change $\mathrm{d}X(v)/\mathrm{d}v$, it exhibits acute sensitivity to localized anomalous step deviations.

**2. Gated Control Path: suppressing out-of-distribution derivative perturbations**
A key practical obstacle to deploying Neural CDEs across diverse real-world agent environments is out-of-distribution (OOD) instability: when exposed to novel agent topologies, different base LLMs, or unfamiliar task formats, spline interpolation can produce atypically steep or directionally erratic derivatives $\mathrm{d}X(u)/\mathrm{d}u$. In an unconstrained CDE, these spurious derivative spikes destabilize the numerical integration, causing false-positive anomaly spikes. Oat addresses this with an adaptive gated control path, introducing a lightweight gating network $q: \mathbb{R}^{d_h+1} \to [0, 1]^{d_h+1}$ to modulate the control derivative element-wise:
$$\frac{\mathrm{d}\tilde{X}(u)}{\mathrm{d}u} = q\left(\frac{\mathrm{d}X(u)}{\mathrm{d}u}; \theta_q\right) \odot \frac{\mathrm{d}X(u)}{\mathrm{d}u}$$
On in-distribution trajectories with smooth dynamics, $q$ maintains high throughput to preserve expressive CDE driving forces; on OOD trajectories with extreme derivative magnitudes or unfamiliar patterns, $q$ adaptively attenuates the signals, preventing them from derailing the latent state. This architectural innovation delivers a substantial OOD gain (+0.172 AUROC) with only a minor in-domain trade-off (-0.028 AUROC).

**3. Step-Level Anomaly Detection: dual strategies balancing budget constraints and statistical guarantees**
At test time, given a failure trajectory $\tau'$, Oat integrates the Neural CDE to predict expected representations $\hat{h}(u_t)$ and computes the Euclidean reconstruction error for each step as its anomaly score $e_t = \| h'_t - \hat{h}(u_t) \|_2^2$. To convert continuous scores into a discrete set of failure-contributing steps $\hat{y}(\tau')$, Oat offers two complementary strategies: first, a distribution-free **Top-$k$ selection** that flags the $k$ steps with the largest anomaly scores (default $k=3$), providing high recall and hit rates when human inspection budgets are fixed; second, an adaptive **Conformal Prediction (CP)** approach, which evaluates nonconformity scores on a held-out calibration set of successful trajectories $\mathcal{D}_{\text{cal}}$ and establishes an adaptive cutoff $\delta$ at the $(1-\alpha)$-quantile. Conformal prediction formally guarantees that the false-positive rate on in-distribution steps is bounded by $\alpha$ (e.g., $\alpha=0.2$), dynamically adjusting the returned error set size per trajectory and substantially boosting Precision.

### A Worked Example
Consider a representative data analysis case on MCP-Atlas evaluated by the authors:
1. **Normal Execution (Steps 1–6)**: The agent authenticates and inspects database collections; its hidden state trajectory aligns tightly with the expected successful flow, keeping anomaly scores low ($e_t < 0.15$).
2. **Onset Error (Step 7)**: The agent queries a target collection, finds no matching records, and fails to handle the empty return properly; instead of adjusting its search query, it issues an invalid tool call. Spline derivatives diverge, and Oat's reconstruction error spikes to $e_7 = 0.82$.
3. **Error Propagation (Steps 8–14)**: The agent enters an unproductive retry loop with contradictory reasoning traces; Oat records elevated anomaly scores ($0.40 \sim 0.60$), reflecting degraded dynamics.
4. **Fatal Unfaithful Assumption (Step 15)**: Unable to obtain data, the agent fabricates an unverified assumption to force completion; Oat detects an anomaly peak at $e_{15} = 0.95$.
5. **Attribution Decision**: Calibrated conformal threshold $\delta=0.38$ filters out early benign steps and flags steps 7, 9, and 15, accurately reconstructing the complete failure progression from root cause to hallucinated termination.

### Loss & Training
Oat is trained end-to-end via mean squared error on successful trajectories $\mathcal{D}_{\text{succ}}$:
$$\mathcal{L}(\theta) = \mathbb{E}_{\tau \sim \mathcal{D}_{\text{succ}}} \left[ \sum_{t=1}^{T_\tau} \| h_t - \hat{h}(u_t) \|_2^2 \right]$$
The model employs minimal parameters: vector field $f$ is a 3-layer MLP (hidden dim 64), gating network $q$ is a 4-layer MLP (hidden dim 12), and representations from layer 64 of Qwen3.5-27B (mean-pooled across tokens) are projected to $d_h=64$ using PCA. Optimization uses an Euler ODE solver with learning rate $4 \times 10^{-5}$, batch size 32, weight decay $1 \times 10^{-5}$, and 300 epochs. An 80/20 train/calibration split is maintained across successful trajectories.

## Key Experimental Results

### Main Results
Evaluation was conducted on MCP-Atlas (in-domain single-agent tool use; 103 successful training trajectories, 88 failure test trajectories) and Who&When (out-of-distribution multi-agent collaboration generated by GPT-4o; 184 failure test trajectories). Set-based overlap metrics and threshold-agnostic ranking metrics (AUROC, AUPRC) were computed.

| Dataset | Approach | Precision | Recall | F1 | Hit Rate | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|
| **MCP-Atlas**<br/>(In-Domain) | Random-Step | 0.284 | 0.246 | 0.255 | 0.284 | 0.529 | 0.226 |
| | First-Step | 0.136 | 0.108 | 0.116 | 0.136 | 0.469 | 0.206 |
| | OC-SVM | 0.311 | 0.695 | 0.411 | 0.772 | 0.569 | 0.282 |
| | Isolation Forest | 0.314 | 0.691 | 0.411 | **0.784** | 0.589 | 0.295 |
| | GPT-4o (Prompting) | 0.233 | 0.210 | 0.212 | 0.250 | 0.509 | 0.217 |
| | GPT-5 (Prompting) | 0.217 | 0.183 | 0.181 | 0.250 | 0.515 | 0.217 |
| | **Oat (Top-$k$, $k=3$)** | 0.321±0.006 | **0.706±0.015** | 0.420±0.008 | 0.777±0.012 | **0.629±0.007** | **0.324±0.009** |
| | **Oat (CP, $\alpha=0.2$)** | **0.443±0.019** | 0.484±0.018 | **0.435±0.013** | 0.566±0.024 | **0.629±0.007** | **0.324±0.009** |
| **Who&When**<br/>(OOD) | Random-Step | 0.137 | 0.137 | 0.137 | 0.137 | 0.547 | 0.061 |
| | First-Step | 0.115 | 0.115 | 0.115 | 0.115 | 0.535 | 0.057 |
| | GPT-4o (Prompting) | 0.129 | 0.198 | 0.151 | 0.198 | 0.566 | 0.066 |
| | GPT-5 (Prompting) | 0.111 | 0.275 | 0.152 | 0.275 | 0.584 | 0.078 |
| | **Oat (Top-$k$, $k=3$)** | 0.150±0.002 | **0.451±0.006** | **0.225±0.003** | **0.451±0.006** | **0.758±0.005** | **0.128±0.004** |
| | **Oat (CP, $\alpha=0.2$)** | **0.184±0.005** | 0.330±0.016 | 0.211±0.006 | 0.330±0.016 | **0.758±0.005** | **0.128±0.004** |

In terms of compute efficiency and latency, Oat achieves orders-of-magnitude gains over frontier prompting pipelines:

| Dataset | Approach | # Output Tokens ↓ | Attribution Latency (ms) ↓ | VRAM Required |
|---|---|---|---|---|
| **MCP-Atlas** | GPT-4o | 121 ± 31 | 4,241 ± 1,684 | Cloud API |
| | GPT-5 | 3,012 ± 683 | 39,626 ± 11,079 | Cloud API |
| | **Oat** | **0** | **7 ± 4** | **< 1 GB** |
| **Who&When** | GPT-4o | 118 ± 33 | 4,522 ± 2,351 | Cloud API |
| | GPT-5 | 2,694 ± 808 | 37,819 ± 14,281 | Cloud API |
| | **Oat** | **0** | **16 ± 22** | **< 1 GB** |

### Ablation Study

Comprehensive ablations isolate the impact of continuous modeling, the gating network, pooling strategies, and representation layers:

| Dimension | Configuration | AUROC / F1 | Finding & Takeaway |
|---|---|---|---|
| **Dynamical Model** | Neural CDE (Full Model) | **0.629 / 0.435** | Continuous input conditioning captures irregular step dynamics effectively |
| | Neural ODE | 0.561 / 0.332 | Rigid flow from initial query fails to capture diverse multi-path solutions |
| | Discrete RNN | 0.554 / 0.320 | Discrete recurrence misses continuous velocity and irregular step intervals |
| **Gated Control** | With Gated Control (OOD) | **0.758 (OOD)** | Suppresses OOD derivative magnitude spikes, yielding +0.172 AUROC gain |
| | Without Gated Control (OOD) | 0.586 (OOD) | Unconstrained derivatives disrupt integration under domain shifts |
| **Pooling Strategy** | Mean-pooling across tokens | **0.435 (F1)** | Captures rich intermediate reasoning and parameter construction |
| | Last-token representation | 0.312 (F1) | Discards intermediate thought traces where errors initially emerge |
| **Layer Depth** | Layer 64 (Final layer) | **0.435 (F1)** | Late layers encode high-level semantic intent and task progress |
| | Layer 32 (Middle layer) | 0.345 (F1) | Incomplete semantic abstraction elevates baseline reconstruction error |
| | Layer 0 (Embedding layer) | 0.221 (F1) | Surface lexical embeddings fail to provide goal-oriented dynamical signals |

### Key Findings
- **Unsupervised one-class learning outperforms frontier LLM prompting**: Trained on only ~80 successful trajectories, Oat achieves an F1 score of 0.435 on MCP-Atlas, more than doubling GPT-5 (0.181) and GPT-4o (0.212). This demonstrates that frontier LLMs struggle with attention dispersion over long reasoning trajectories, whereas latent dynamical anomalies provide a much cleaner diagnostic signal.
- **Continuous differential equations beat discrete sequence models**: Neural CDE consistently outperforms Neural ODE and discrete RNNs, confirming that continuous time-interval modeling and continuous trajectory conditioning are both essential.
- **Extreme compute efficiency enables real-time deployment**: Oat eliminates LLM generation at test time, executing an attribution pass in 7–16 ms—200× to 5000× faster than GPT-5—while requiring under 1 GB VRAM.
- **Onset sensitivity and decaying propagation scores**: On Who&When, 68.13% of earliest errors identified by Oat precede or coincide with annotated decisive errors. Furthermore, qualitative cases reveal that anomaly scores peak at root-cause steps and decay gracefully across downstream inherited error steps.

## Highlights & Insights
- **Paradigm shift from fault modeling to normality flow**: Rather than chasing combinatorial error taxonomies or gathering ambiguous negative labels, Oat reframes attribution around the stability of successful execution, sidestepping the need for counterfactual annotations.
- **Principled synthesis of Neural CDEs and agent representation space**: By addressing the vulnerability of neural differential equations to irregular step sequences and out-of-distribution derivative spikes via an adaptive gating network, the paper provides a robust template for applying continuous dynamical systems to discrete LLM architectures.
- **Pluggable proxy-encoder compatibility**: Oat retains high diagnostic efficacy when using open proxy models (e.g., Llama-4-Scout, Gemma-4) to encode trajectories generated by black-box proprietary LLMs, making it readily deployable as an external, vendor-agnostic auditing sidecar.

## Limitations & Future Work
- **Anomaly detection is a surrogate, not true causality**: Deviations from normal flow do not guarantee causal culpability (some non-causal steps look unusual, and some fatal errors look deceptively normal). Future research could combine Neural CDEs with counterfactual intervention rollouts.
- **Cold-start dependency on successful trajectories**: In nascent or ultra-complex tasks where the agent success rate is near zero, collecting calibration trajectories is difficult. Extending unsupervised attribution to label-free or mixed unverified trajectories remains an open frontier.
- **Fixed thresholding under compounding errors**: Global conformal thresholds can miss subtle early reasoning deviations if subsequent execution errors trigger massively higher anomaly magnitudes. Trajectory-level adaptive thresholding could improve multi-step recall.

## Related Work & Insights
- **vs. Who&When (Zhang et al., ICML 2025)**: Established the multi-agent failure attribution benchmark using prompt-based LLM judges. Oat improves F1 by 7% on their benchmark while slashing inference latency from 40 seconds to under 20 milliseconds.
- **vs. Step-level RL Post-Training (Zhang et al., 2025)**: Relies on expensive reinforcement learning (e.g., GRPO) over synthetic error-annotated trajectories. Oat requires zero failure labels and trains in minutes on 100 successful runs.
- **vs. Robotics One-Class Trajectory Anomaly Detection**: Robotics literature applies one-class models strictly to trajectory-level binary classification (success vs. failure). Oat successfully generalizes one-class dynamics to fine-grained, step-level localization within discrete reasoning agents.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of Neural CDEs and one-class learning for step-level agent failure attribution]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across in-domain tool use and OOD multi-agent benchmarks, paired with exhaustive ablations and case studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulations, coherent motivation narrative, and well-designed experimental figures and tables]
- Value: ⭐⭐⭐⭐⭐ [Delivers a practical, lightweight, and low-latency diagnostic solution ready for production-grade agent observability]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Tools as Continuous Flow for Evolving Agentic Reasoning](https://en.papernotes.org/NeurIPS2026/llm_agent/tools_as_continuous_flow_for_evolving_agentic_reasoning/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[ICLR 2026\] AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?](../../ICLR2026/llm_agent/agentracer_who_is_inducing_failure_in_the_llm_agentic_systems.md)
- [\[NeurIPS 2026\] GUITAR: Structured Failure Diagnosis of GUI Agents via State Transitions](https://en.papernotes.org/NeurIPS2026/llm_agent/guitar_structured_failure_diagnosis_of_gui_agents_via_state_transitions/)
- [\[NeurIPS 2026\] Automata from Agent Traces: Failure and Next-Step Prediction](automata_from_agent_traces_failure_and_next_step_prediction.md)

</div>

<!-- RELATED:END -->
