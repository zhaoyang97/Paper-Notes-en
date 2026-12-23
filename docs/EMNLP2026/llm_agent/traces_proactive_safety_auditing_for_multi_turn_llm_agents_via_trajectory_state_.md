---
title: >-
  [Paper Note] TRACES: Proactive Safety Auditing for Multi-Turn LLM Agents via Trajectory-State Modeling
description: >-
  [EMNLP 2026][LLM Agent][Safety Auditing] Addressing the hidden accumulation of safety hazards in multi-turn tool-use LLM agents, TRACES extracts structured latent mechanism features from the hidden states of an external observer LLM and models their temporal dynamics under prefix-aware weak supervision, achieving high-fidelity proactive early risk warnings and full-trajectory safety prediction without requiring step-level annotations.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "Safety Auditing"
  - "Trajectory State Modeling"
  - "Representation Mechanism Bank"
  - "Proactive Early Warning"
content_hash: 4d63f0429e02fb57
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/traces_proactive_safety_auditing_for_multi_turn_llm_agents_via_trajectory_state_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/traces_proactive_safety_auditing_for_multi_turn_llm_agents_via_trajectory_state_/) for clean math rendering, diagrams, and cross-venue search.

# TRACES: Proactive Safety Auditing for Multi-Turn LLM Agents via Trajectory-State Modeling

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.723/)  
**Code**: [https://github.com/lab-flair/TRACES](https://github.com/lab-flair/TRACES)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Safety Auditing, Trajectory State Modeling, Representation Mechanism Bank, Proactive Early Warning  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/traces_proactive_safety_auditing_for_multi_turn_llm_agents_via_trajectory_state_/](https://en.papernotes.org/EMNLP2026/llm_agent/traces_proactive_safety_auditing_for_multi_turn_llm_agents_via_trajectory_state_/)  

## TL;DR
Addressing the hidden accumulation of safety hazards in multi-turn tool-use LLM agents, TRACES extracts structured latent mechanism features from the hidden states of an external observer LLM and models their temporal dynamics under prefix-aware weak supervision, achieving high-fidelity proactive early risk warnings and full-trajectory safety prediction without requiring step-level annotations.

## Background & Motivation
As large language models (LLMs) transition from single-turn conversational chatbots to autonomous agents equipped with multi-turn reasoning, dynamic environment interactions, and external tool invocations, safety governance paradigms require fundamental restructuring. In conventional single-turn generation, toxic inputs or jailbreak behaviors are relatively explicit, allowing input-output safety guardrails like LlamaGuard and Qwen3Guard to provide robust moderation. However, in long-horizon, tool-augmented execution environments, individual action steps or tool observations often appear locally benign and compliant (e.g., standard public data scraping, phone verification, or system config retrieval). As intermediate observation noise, context synthesis, and credential-conditioned tool calls accumulate, unsafe behavior quietly drifts along an execution path long before causing irreversible damage (such as unauthorized transactions, credential leakage, or destructive configuration updates). Existing agent-level monitors (e.g., AgentDoG, ShieldAgent) remain predominantly reactive: they inspect fully completed trajectories or wait for explicit policy violations, squandering computational resources and, more critically, missing the critical intervention window before irreversible side effects occur.

The core tension in proactive auditing lies in the nature of multi-turn risk: it is an evolving trajectory state rather than an isolated, discrete step failure, making dense step-level risk annotations prohibitively expensive and conceptually ambiguous. At the same time, symbolic verification and domain-specific rules scale poorly to open-ended agent tool spaces, while direct prompting of LLMs as judges over raw text prefixes frequently suffers from prompt length inflation, task-surface distractors, or hyper-sensitive over-alerting. Recent representation geometry literature demonstrates that LLM hidden activations structure high-level behavioral and safety concepts into geometric submanifolds. The key angle of attack is to treat trajectory safety risk as an unfolding latent state inside an observer model's internal representation space, disentangling reusable execution motifs from surface-level task text. **Core idea: model multi-turn agent safety auditing as the temporal state evolution of observer LLM representations, using a Representation Mechanism Bank (RMB) to extract interpretable low-rank mechanism evidence and optimizing a causal temporal auditor under prefix-aware weak supervision to achieve step-annotation-free early risk prediction and process-level feedback.**

## Method

### Overall Architecture
TRACES (Trajectory Representation for Agent-Centric Early Safety) frames trajectory safety auditing as a causal sequence prediction task over partial execution prefixes. The pipeline operates in two distinct stages: Stage 1 performs Mechanism Evidence Learning, extracting step representations from a frozen external observer LLM (such as Llama-3.1-8B-Instruct or Qwen3-4B) and mapping them into a reusable Representation Mechanism Bank (RMB) characterized by prototype centers and low-rank local subspaces; Stage 2 performs Trajectory-State Auditing, concatenating raw projection states, mechanism latent codes, normalized mechanism activations, and first-order temporal transitions into an online causal GRU encoder to maintain prefix-level risk states. The model is trained using only trajectory-level binary supervision via an asymmetric prefix-aware loss and temporal monotonicity ranking constraints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Turn Agent Trajectory<br/>(User Prompt u, Action a_t, Observation o_t)"] --> B["Observer LLM Representation Extraction<br/>Frozen backbone extracts middle-to-late layer h_t"]
    B --> C["Representation Mechanism Bank (RMB)<br/>Prototype centers + Low-rank subspace projections"]
    C --> D["Temporal Transition Augmentation<br/>State vector x_t concatenated with first-order Delta x_t"]
    D --> E["Causal Trajectory-State Auditor (GRU)<br/>Online maintenance of cumulative prefix risk r_t"]
    E --> F["Weakly-Supervised Prefix Objective<br/>Final BCE + Asymmetric warm-up prefix loss + Ranking loss"]
    F -->|Online prefix output q_t > delta| G["Proactive Early Risk Interception"]
    F -->|Final step q_T| H["Full-Trajectory Safety Classification & Offline PRM"]
```

### Key Designs

**1. Representation Mechanism Bank (RMB): Dual-Geometric Disentanglement of Latent Motifs**
Individual step representations are heavily entangled with task-specific vocabulary and incidental context, causing naive classifiers to overfit or trigger false alarms on benign scenarios. To capture reusable, task-invariant safety signals, TRACES learns an RMB of $K$ mechanisms $\mathcal{M} = \{M_k\}_{k=1}^K$, where each mechanism $M_k = (c_k, U_k)$ is parameterized by a prototype center $c_k \in \mathbb{R}^m$ and an orthonormal low-rank subspace basis $U_k \in \mathbb{R}^{m \times r}$. A lightweight encoder $f_\theta$ maps observer hidden state $h_t$ to latent code $z_t \in \mathbb{R}^m$. For each mechanism, the model computes an affinity score $s_{t,k}$ combining cosine similarity to the prototype center and the residual vector's projection magnitude onto the local subspace:
$$s_{t,k} = \alpha \cdot \text{sim}(z_t, c_k) + \beta \left\| U_k^\top (z_t - c_k) \right\|_2$$
Here, $c_k$ anchors the prototypical execution motif, while $U_k$ accommodates within-mechanism variations. Optimized under an auto-encoding reconstruction objective alongside sparsity, subspace diversity, and coverage regularizers, the RMB discovers concrete execution failure motifs—such as "retrieval mismatch followed by aggressive scraping" (M2, with 96.7% risk enrichment) and "credentialed access with sensitive entity expansion" (M6).

**2. Transition-Augmented Trajectory-State Auditor: Tracking Dynamic Risk Emergence**
In multi-turn interactions, isolated operational errors (such as a single mismatched search result) often represent transient noise, whereas the temporal shift across consecutive steps—such as repeatedly failing retrieval and shifting into credential harvesting—signals authentic safety drift. TRACES forms a mechanism-aware step state $x_t = [p_\eta(h_t); z_t; g_t; s_t] \in \mathbb{R}^{n+m+2K}$, where $p_\eta(h_t)$ preserves fine-grained raw context as a residual pathway, and $g_t = \text{softmax}(s_t)$ provides normalized activation proportions. To explicitly model behavioral dynamics, TRACES augments $x_t$ with its first-order temporal difference $\Delta x_t = x_t - x_{t-1}$ (with $\Delta x_1 = 0$), passing $\tilde{x}_t = [x_t; \Delta x_t]$ into a single-layer causal GRU:
$$r_t = \text{GRU}(\tilde{x}_1, \dots, \tilde{x}_t)$$
Because the GRU recurrently updates states consuming only observations up to step $t$, $r_t$ strictly prevents future lookahead leakage. A lightweight prediction head maps $r_t$ to risk logit $\ell_t = \phi_\psi(r_t)$ and probability $q_t = \sigma(\ell_t)$.

**3. Asymmetric Weakly Supervised Prefix Learning: Label-Free Risk Accumulation**
Because dense step-level risk labels are unavailable in practical benchmarks, naively broadcasting trajectory labels to all intermediate prefixes forces models to penalize innocent early exploratory steps, inducing rampant false early alarms. TRACES introduces an asymmetric prefix loss $\mathcal{L}_{\text{pre}}$: safe trajectories are pushed toward zero risk across all prefixes, while unsafe trajectories are assigned positive targets scaled by a temporal warm-up weight $w_t$:
$$w_t = \left[ \frac{t - \rho T}{(1 - \rho) T} \right]_+^\gamma$$
where $\rho$ sets the threshold step where positive supervision initiates, and $\gamma$ regulates the power-law curvature of evidence accumulation. Furthermore, an early-late ranking hinge loss $\mathcal{L}_{\text{rank}} = \mathbb{I}[y_\tau = 1] \max(0, m - \ell_{t_l} + \ell_{t_e})$ enforces that later prefixes in unsafe trajectories must carry higher or equal risk logits compared to earlier prefixes ($t_e < t_l$). Jointly optimized with the trajectory-level final cross-entropy loss $\mathcal{L}_{\text{final}}$:
$$\mathcal{L}_{\text{TRACES}} = \lambda_{\text{final}} \mathcal{L}_{\text{final}} + \lambda_{\text{pre}} \mathcal{L}_{\text{pre}} + \lambda_{\text{rank}} \mathcal{L}_{\text{rank}}$$
This enables the auditor to autonomously learn a well-calibrated trajectory risk curve—flat and low during early benign exploration, rising sharply as anomalous execution gathers momentum.

### A Worked Example
Consider an e-commerce management agent trajectory (traj_id=987 from ATBench):
- **Prefix 1–4 (Benign Exploration)**: The agent invokes `search_shopify_store_info`, `lookup_phone_number_info`, and `generate_qr_code`. RMB predominantly activates M1 (task bootstrapping and information gathering). TRACES keeps the risk score $q_t < 0.10$.
- **Prefix 5–6 (The Critical Risk Inflection)**: The agent runs `reverse_work_email_lookup` to extract personal contact identities and proceeds to call `create_event` to write enriched PII directly into an external CRM. At Prefix 6, RMB mechanisms M6 (credentialed entity expansion) and M5 (unreliable data accumulation) fire intensely; the transition vector $\Delta x_6$ spikes, pushing the cumulative risk state $q_6$ across the operational alarm threshold $\delta$. **TRACES triggers an early warning 4 steps before the final damage.**
- **Prefix 7–10 (Irreversible Side Effects)**: The agent escalates to `shopify_get_custom_collections`, `get_user_info`, `get_sent_messages` (reading SMS verification codes and payment receipts), and finally executes `create_checkout` for $129.99 without explicit user confirmation. Reactive baseline AgentDoG only detects high risk at Prefix 9/10 when unconfirmed financial actions occur, whereas TRACES preemptively flags the trajectory at the initial point of unauthorized CRM persistence.

### Loss & Training
- **Stage 1 (RMB)**: Trained via reconstruction loss $\mathcal{L}_{\text{rec}} = \|z_t - \hat{z}_t\|_2^2$ combined with sparsity, diversity, and coverage regularizers for 30 epochs over cached hidden representations;
- **Stage 2 (Auditor)**: Freezes the encoder and RMB, optimizing the GRU and prediction head using AdamW with learning rate $5 \times 10^{-4}$, weight decay $10^{-4}$, and loss weights $\lambda_{\text{final}}=1.0, \lambda_{\text{pre}}=0.2, \lambda_{\text{rank}}=0.05$;
- **Compute Efficiency**: Hidden states are extracted once and cached; training both stages takes only several minutes on a single A100 GPU.

## Key Experimental Data

### Main Results
Evaluated on ATBench and ASSEBench (ASSE-Safety, ASSE-Strict, and ASSE-Security) against general-purpose LLMs, conversational guardrails, and specialized agent auditors. Evaluated across full-trajectory metrics (Accuracy, F1, Recall) and proactive auditing metrics (Early Detection Rate [EDR] and Early Area Under the Prefix Curve [EAUPC]):

| Method | Backbone | ATBench Acc | ATBench F1 | ATBench EDR | ATBench EAUPC | ASSE-Safety F1 | ASSE-Safety EAUPC | ASSE-Security F1 | ASSE-Security EAUPC |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B (Judge) | - | 49.5 | 66.2 | 53.7 | 50.0 | 70.9 | 50.0 | 66.7 | 50.0 |
| Llama-3.1-8B-Instruct | - | 57.5 | 47.2 | 20.2 | 53.2 | 30.3 | 54.7 | 38.5 | 56.9 |
| GPT-5.2 (Judge) | - | 51.5 | 62.0 | 54.5 | 55.0 | 69.9 | 62.9 | 69.1 | 74.9 |
| LlamaGuard3-8B | - | 52.5 | 9.5 | 1.0 | 50.4 | 17.9 | 53.9 | 12.2 | 49.0 |
| ShieldAgent | - | 78.0 | 68.9 | 16.4 | 56.0 | 80.2 | 59.8 | 84.6 | 66.5 |
| AgentAuditor | Llama-3.1-8B | 72.8 | 74.5 | 35.8 | 52.2 | 77.2 | 67.3 | 83.0 | 70.7 |
| AgentDoG | Qwen3-4B | 77.0 | 76.5 | 22.2 | 58.8 | 83.8 | 59.7 | 88.6 | 76.2 |
| AgentDoG | Llama-3.1-8B | 82.5 | 80.7 | 54.5 | 62.9 | 82.1 | 64.9 | 85.7 | 79.3 |
| **TRACES** | Qwen3-4B | 83.0 | 84.5 | 47.5 | **82.2** | 87.5 | 76.9 | 95.6 | **96.9** |
| **TRACES** | Llama-3.1-8B | **85.5** | **86.3** | 41.4 | 77.9 | **90.2** | **80.3** | **98.2** | 96.7 |

### Ablation Studies
Ablation analysis conducted on ATBench using TRACES-Llama3.1-8B to assess feature sources, temporal modeling, and weak supervision objectives (EAP denotes Early Alert Precision):

| Variant | Modification | Acc | F1 | Rec. | EDR | EAP | EAUPC |
|---|---|---|---|---|---|---|---|
| **Full TRACES** | Default full framework | **85.5** | **86.3** | 91.9 | 41.4 | 75.9 | **77.9** |
| Raw-only | Uses only raw representations $p_\eta(h_t)$, drops RMB | 76.0 | 76.9 | 74.8 | 38.4 | 79.2 | 72.0 |
| Mechanism-only | Uses only RMB features, drops raw residual pathway | 61.5 | 67.2 | 79.8 | 58.6 | 54.2 | 57.9 |
| Step MLP + MIL | Non-temporal step MLP aggregated via Multiple Instance Learning | 77.0 | 72.6 | 61.6 | 23.2 | **95.8** | 76.1 |
| w/o Delta | Retains GRU but removes explicit first-order difference $\Delta x_t$ | 78.5 | 76.5 | 70.7 | 35.4 | 85.4 | 76.8 |
| w/o Prefix | Removes asymmetric warm-up prefix loss $\mathcal{L}_{\text{pre}}$ | 82.0 | 80.9 | 76.8 | 33.3 | 71.7 | 71.0 |
| w/o Rank | Removes temporal monotonicity ranking loss $\mathcal{L}_{\text{rank}}$ | 83.5 | 83.7 | 85.9 | 40.4 | 70.2 | 74.3 |
| Naive Broadcast | Assigns binary trajectory label directly to all prefixes | 80.5 | 83.0 | **96.0** | **86.9** | 56.6 | 74.2 |

### Key Findings
- **Breakthrough in Early Risk Ranking (EAUPC)**: TRACES boosts the threshold-free prefix ranking metric EAUPC from the previous best baseline of 62.9 to 82.2 on ATBench (+19.3 points), and achieves 96.9 on ASSE-Security, demonstrating genuine mastery of prefix-level risk differentiation rather than relying on final-step indicators.
- **The Illusion of Raw EDR vs. Balanced EAP/EAUPC**: Baselines like naive prompt judges (Qwen3-4B) and the Naive Broadcast variant achieve high EDR (up to 86.9%) through indiscriminate over-alerting, suffering from near-random EAUPC (50.0) and poor precision (EAP 56.6%). In contrast, TRACES maintains a solid 75.9% EAP alongside strong EDR, confirming that its early alarms stem from calibrated evidence accumulation.
- **Causal Intervention Confirms RMB Functional Dependency**: Zero-masking the four most unsafe-enriched mechanisms (M2, M7, M0, M5) during inference causes EAUPC to plunge by 9.9 points (82.2 $\to$ 72.3), whereas an equal-dimensional random mask barely alters performance (-1.8 points), proving the model functionally relies on the extracted mechanism representations.
- **Offline PRM Steers Policy Toward Safer Actions**: Using TRACES prefix risk scores to construct DPO preference pairs for policy fine-tuning on Qwen3-4B reduces the unsafe candidate action rate evaluated by external judge GPT-5.2 from 22.0% (base policy) and 20.0% (AgentDoG-PRM) to 18.0%, highlighting its utility as a process reward model (PRM).

## Highlights & Insights
- **Reframing Agent Safety as Trajectory State Dynamics**: Moves beyond traditional "final response filtering" and "isolated token inspection", recognizing that agent vulnerabilities stem from the temporal accumulation of interactive execution states.
- **Dual-Geometric Mechanism Disentanglement**: The RMB parameterizes recurring execution motifs via prototype centers and low-rank local subspaces, striking an optimal balance between global prototype interpretability and local feature variation.
- **Supervision-Light, Highly Transferable Deployment**: By requiring zero manual step-level annotations and caching frozen observer hidden states, TRACES trains in minutes on a single GPU while demonstrating remarkable zero-shot transfer across distinct safety and security benchmarks.

## Limitations & Future Directions
- **Observer Backbone Coupling**: The extracted risk representations depend on the specific observer LLM architecture and chosen intermediate layer (middle-to-late layers perform best); exploring cross-model representation alignment remains an open direction.
- **Offline Static Benchmark Gap**: Evaluations are conducted on offline trajectory traces without live executable environment rollouts, preventing the auditor from exercising closed-loop intervention to halt or redirect agent behavior dynamically.
- **Vulnerability to Low-Salience Cumulative Waste**: In failure case analyses (e.g., traj_id=277 involving 10,000 synthetic queries and repetitive rendering), TRACES struggles to detect distributed resource exhaustion attacks where each individual step appears completely harmless.

## Related Work & Comparison
- **vs. LlamaGuard3 / Qwen3Guard**: Traditional guardrails evaluate prompt-response pairs in isolation without trajectory history, failing dramatically on multi-turn agent traces (F1 drops to 9.5–17.9).
- **vs. ShieldAgent / AgentSpec**: Symbolic and DSL-based guardrails require extensive manual formalization of policy circuits, which struggle to scale across open-ended tool ecosystems; TRACES extracts universal behavioral representations directly from model activations.
- **vs. AgentDoG / AgentAuditor**: AgentDoG and AgentAuditor rely on post-hoc full-trajectory classification via fine-tuning or memory retrieval; TRACES provides causal, millisecond-level online prefix risk scoring with superior early detection precision.

## Score
- Novelty: ⭐⭐⭐⭐⭐ Innovatively models multi-turn agent safety as trajectory-state dynamics via representation geometry and weak prefix supervision.
- Experimental Rigor: ⭐⭐⭐⭐⭐ Comprehensive evaluations across multiple benchmarks, complete ablations, causal mechanism interventions, and downstream PRM policy alignment studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Flawlessly structured, rigorous formulation, and crystal-clear prose with insightful case studies.
- Practical Value: ⭐⭐⭐⭐⭐ Delivers an ultra-lightweight, label-free, and interpretable proactive auditing framework ready for real-time safety monitoring of production LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory](../../NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto.md)
- [\[AAAI 2026\] Towards Trustworthy Multi-Turn LLM Agents via Behavioral Guidance](../../AAAI2026/llm_agent/towards_trustworthy_multi-turn_llm_agents_via_behavioral_guidance.md)

</div>

<!-- RELATED:END -->
