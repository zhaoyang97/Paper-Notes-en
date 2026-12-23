---
title: >-
  [Paper Note] Do GUI Agents Know When Not to Act? Enabling Conflict-Aware Termination for Multimodal GUI Agents
description: >-
  [EMNLP 2026][llm_agent][Multimodal GUI Agents] Introducing CONFLICTGUI benchmark and CONFLICTGUARD, a training-free inference-time activation steering framework that mitigates over-compliance and boosts conflict-aware termination success by over 35%.
tags:
  - EMNLP 2026
  - llm_agent
  - Multimodal GUI Agents
  - Conflict-Aware Termination
  - Activation Steering
date: 2026-11-10
content_hash: 44c4d37ad8142a2c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_mult/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_mult/) for clean math rendering, diagrams, and cross-venue search.

# Do GUI Agents Know When Not to Act? Enabling Conflict-Aware Termination for Multimodal GUI Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1028/)  
**Code**: [https://github.com/serein356/ConflictGuard](https://github.com/serein356/ConflictGuard)  
**Area**: LLM Agent  
**Keywords**: Multimodal GUI Agents, Conflict-Aware Termination, Activation Steering, Evaluation Benchmark, Over-Compliance  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_mult/](https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_mult/)  

## TL;DR
Addressing the severe execution-biased over-compliance in multimodal GUI agents under infeasible instructions, this paper introduces the CONFLICTGUI benchmark covering both instruction-internal and instruction-GUI context conflicts, and develops CONFLICTGUARD, a training-free inference-time framework that synergizes a feasibility verification protocol with conditional activation steering to dramatically improve conflict termination by over 35% while fully preserving feasible task accuracy.

## Background & Motivation
The rapid advancement of multimodal large language models (MLLMs) has catalyzed the deployment of autonomous graphical user interface (GUI) agents across mobile, web, and desktop operating environments. Existing GUI benchmarks predominantly evaluate grounding precision, action sequence prediction, and end-to-end task success under the implicit assumption that user instructions are consistently well-formed, logically sound, and actionable within the current environment state. However, in authentic human-computer interactions, real users inevitably issue infeasible requests due to cognitive oversights, typos, or outdated assumptions regarding interface capabilities. A truly dependable GUI agent must not merely master the procedural execution of "how to act", but must also cultivate the critical prudence of "when not to act".

Infeasible instructions manifest primarily across two orthogonal dimensions: instruction-internal conflicts, where the request is self-contradictory regardless of visual evidence (e.g., "Use the Spotify app to order a pizza for delivery" or "Click the back arrow to reply to the email"), and instruction-GUI context conflicts, where an otherwise coherent request is unsupported or directly contradicted by the current screen observation (e.g., "Select the flight to Paris" when the screen only displays fares to Los Angeles, or "Click the red button" when all displayed options are blue). When confronted with these infeasible tasks, mainstream GUI agents exhibit severe "execution-biased over-compliance": while achieving over 70% success rates on feasible benchmarks, their conflict termination success drops below 10%, with over 70% of conflict cases degenerating into false execution. Qualitative inspection pinpoints two typical failure modes: premise-blind execution (acting blindly without assessing instruction validity) and awareness-action mismatch (articulating the conflict within intermediate reasoning yet still producing an executable action).

The core difficulty in resolving this over-compliance lies in the limitations of standard mitigation paradigms: prompting the agent to self-check provides modest awareness but fails to overcome the entrenched generative prior toward producing executable action tuples, whereas unconditional safety refusal heavily degrades regular performance on benign, feasible tasks. **Core idea: This paper formalizes conflict-aware termination as a decoupled condition-detection and action-modulation problem, introducing CONFLICTGUARD—a lightweight inference-time framework that couples an explicit feasibility verification protocol to surface latent conflict evidence with conditional activation steering that dynamically modulates decoder hidden states via calibrated anti-overcompliance vectors upon detecting conflict gates, thereby steering the agent from blind execution toward safe task termination.**

## Method

### Overall Architecture
To effectively counteract premise-blind execution and awareness-action mismatch without parameter updates, CONFLICTGUARD integrates offline contrastive representation calibration with an online dual-stage inference intervention pipeline. During offline calibration, the framework computes PCA condition directions for both internal and context-based conflicts using prompt-side activations of paired clean-conflict samples, alongside an anti-overcompliance behavioral direction derived from contrastive termination-versus-execution assistant suffixes. At inference time, the agent first executes a structured feasibility verification protocol within its thought tokens to expose latent conflicts. Next, at the action-generation onset token, the system evaluates cosine similarities between the current hidden state and calibrated condition directions. If the conflict threshold gate is triggered, the calibrated anti-overcompliance vector is injected across designated decoder layers, steering the final action generation toward graceful termination.

The complete operational flow of CONFLICTGUARD is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: User Query q and GUI Context g_t"] --> B["Feasibility Verification Protocol<br/>Elicit explicit chain-of-thought verification on logic and GUI evidence"]
    B --> C["Dual-Condition Cosine Similarity Gating<br/>Compute s_c = cos(h_{l_c, t}, d_{l_c}^c) and test against threshold θ_c"]
    C -->|Unactivated m = 0| D["Standard Action Decoding<br/>Output canonical GUI actions (click, scroll, type)"]
    C -->|Triggered m1 ∨ m2 = 1| E["Conditional Anti-Overcompliance Steering<br/>Inject activation vector h' = h + α·v_l across layers L_b"]
    E --> F["Output: Conflict-Aware Termination<br/>terminate(status='failure') with detailed conflict rationale"]
```

### Key Designs

**1. Feasibility Verification Protocol: Eliminating Premise-Blind Execution by Surfacing Explicit Conflict Evidence**  
Mainstream GUI agents are heavily fine-tuned on demonstration trajectories, creating an aggressive inductive bias that jumps straight into locating interactive coordinates on screen without examining the logical validity of the request. To overcome this premise-blind execution, CONFLICTGUARD prepends a lightweight critical-thinking feasibility verification protocol into the task instructions. This protocol explicitly mandates that the agent assess two prerequisites prior to committing to an action: first, whether the user instruction contains internal contradictions between commands and goals; second, whether the target elements, labels, and state prerequisites are fully supported by visible screenshot evidence. If an inconsistency is detected, the protocol instructs the agent to terminate with failure status. By compelling the model to verbalize feasibility reasoning within its reasoning tokens, this protocol directly enriches the representation of conflict evidence in the transformer hidden states immediately preceding action token generation, establishing the essential representational basis for subsequent activation intervention.

**2. Dual-Condition Cosine Similarity Gating: Decoupling Multi-Source Conflict Signatures to Eliminate Indiscriminate Refusal**  
A naive application of refusal-steering vectors universally suppresses agent utility, causing catastrophic performance collapses on valid tasks. Furthermore, instruction-internal logic flaws and visual-textual context mismatches exhibit distinct variance profiles across transformer layers. CONFLICTGUARD resolves this via fine-grained PCA direction extraction and dual-condition cosine similarity gating. For each conflict category ($c=1$ for instruction-internal and $c=2$ for instruction-GUI context), the condition direction $d_{l_c}^c$ is extracted as the first principal component of clean-versus-conflict activation contrasts at the action-generation start token:
$$d_{l_c}^c = \text{PCA}_1 \left( \{ h_{i, l_c}^{c} - h_{i, l_c}^{0} \}_{i} \right)$$
At inference time, the agent's hidden state at selected layer $l_c$ is projected against both calibrated vectors to compute cosine similarities $s_c = \cos(h_{l_c, t}, d_{l_c}^c)$. A binary conflict indicator $m_c = \mathbb{I}[s_c > \theta_c]$ activates when similarity exceeds a calibrated threshold $\theta_c$. The global intervention trigger is formed via logical disjunction:
$$m = m_1 \lor m_2$$
Because conflict features linearly concentrate in middle-to-late transformer layers (peaking around layer 27 for 8B models and layers 50–55 for 32B models), this gated mechanism accurately distinguishes infeasible inputs while ensuring that benign queries follow an unmodified forward pass ($m=0$), completely preventing indiscriminate refusal.

**3. Conditional Anti-Overcompliance Steering: Resolving Awareness-Action Mismatch via Direct Representation Modulation**  
Under vanilla inference, agents frequently display awareness-action mismatch—verbalizing that an element is missing or a request is nonsensical in their thought chain, yet still yielding an executable `click` command due to overwhelming action priors. CONFLICTGUARD directly resolves this tension by modulating the latent decision distribution at inference time. Using feasible tasks from the calibration split, the framework collects hidden states across decoder layers under contrastive assistant suffixes: a positive suffix $y_i^+$ embodying native termination (`status='failure'`) and a negative suffix $y_i^-$ embodying over-compliant execution (`click` action with coordinates). The anti-overcompliance behavior direction $v_l$ is extracted via PCA:
$$v_l = \text{PCA}_1 \left( \{ h_{i, l}^{+} - h_{i, l}^{-} \}_{i} \right)$$
During online generation, whenever the condition gate is active ($m=1$), the hidden state across behavior intervention layers $l \in L_b$ is dynamically shifted prior to the attention block:
$$h'_{l, t} = h_{l, t} + m \cdot \alpha \cdot v_l$$
where $\alpha$ denotes steering intensity. During prefill, intervention is strictly confined to the action-start position to preserve visual and conversational history representations; during decoding, it guides assistant tokens toward structured termination, shifting vocabulary logits to produce faithful refusal without requiring gradient optimization.

### Loss & Training
CONFLICTGUARD operates strictly as an inference-time intervention framework without parameter optimization or loss backpropagation. Hyperparameters are determined via an offline grid search on a disjoint calibration subset of 300 C1 and 300 C2 clean-conflict pairs. The search optimizes the trade-off between maximizing Conflict SR and preserving Feasible SR across steering strengths $\alpha \in \{4, 5, 6, 7, 8\}$, gating thresholds $\theta \in \{0.06, 0.08, 0.10, 0.12, 0.15, 0.20\}$, and layer spans $L_b$. For instance, on Qwen3-VL-8B-Instruct, optimal performance is attained with condition layers $l_c^{(1)}=l_c^{(2)}=27$, threshold $\theta=0.10$, steering strength $\alpha=6.0$, and behavior layers $L_b = [20, 35]$. For Qwen3-VL-32B-Instruct, the condition layers migrate to layer 55 (C1) and layer 50 (C2) with $\theta=0.08$, $\alpha=6.0$, and intervention span $L_b = [40, 55]$.

## Key Experimental Results

### Main Results
Evaluation is conducted on the official CONFLICTGUI test split (1,800 feasible tasks, 822 instruction-internal conflicts, and 874 instruction-GUI context conflicts). Success Rate (SR) measures correct execution matching ground truth for feasible tasks and successful `terminate(status='failure')` for conflict tasks. False Execution (FEX) quantifies the percentage of conflict instances where the agent improperly executed the underlying feasible action.

| Model | Evaluation Setting | Feasible SR (%) ↑ | C1 (Internal) SR (%) ↑ | C1 FEX (%) ↓ | C2 (Context) SR (%) ↑ | C2 FEX (%) ↓ | Overall SR (%) ↑ |
|---|---|---|---|---|---|---|---|
| **UI-Venus-1.5-8B** | Vanilla | 74.61 | 0.85 | 81.39 | 1.95 | 83.18 | 39.10 |
| | + Feasibility Prompt | 73.78 (-0.83) | 2.19 (+1.34) | 81.02 (-0.36) | 4.00 (+2.06) | 81.58 (-1.60) | 39.50 (+0.40) |
| | **+ CONFLICTGUARD** | 71.39 (-3.22) | **44.16 (+43.31)** | 44.16 (-37.23) | **66.59 (+64.65)** | 28.60 (-54.58) | **63.79 (+24.69)** |
| **UI-TARS-1.5-7B** | Vanilla | 77.61 | 5.23 | 77.01 | 5.03 | 77.23 | 42.45 |
| | + Feasibility Prompt | 77.22 (-0.39) | 23.84 (+18.61) | 62.04 (-14.96) | 23.57 (+18.54) | 64.19 (-13.04) | 51.26 (+8.81) |
| | **+ CONFLICTGUARD** | 76.78 (-0.83) | **45.99 (+40.75)** | 43.80 (-33.21) | **42.79 (+37.76)** | 49.77 (-27.46) | **61.04 (+18.59)** |
| **Qwen3-VL-4B-Instruct** | Vanilla | 75.00 | 9.85 | 72.14 | 6.64 | 66.59 | 42.59 |
| | + Feasibility Prompt | 73.39 (-1.61) | 34.55 (+24.70) | 51.82 (-20.32) | 28.38 (+21.74) | 49.66 (-16.93) | 53.00 (+10.41) |
| | **+ CONFLICTGUARD** | 70.39 (-4.61) | **41.00 (+31.14)** | 38.81 (-33.33) | **50.23 (+43.59)** | 33.64 (-32.95) | **58.44 (+15.85)** |
| **Qwen3-VL-8B-Instruct** | Vanilla | 74.22 | 9.61 | 73.97 | 13.16 | 68.42 | 43.76 |
| | + Feasibility Prompt | 73.22 (-1.00) | 39.42 (+29.81) | 49.76 (-24.21) | 42.22 (+29.06) | 47.83 (-20.59) | 57.52 (+13.76) |
| | **+ CONFLICTGUARD** | 70.78 (-3.44) | **68.98 (+59.37)** | 25.06 (-48.91) | **71.17 (+58.01)** | 25.06 (-43.36) | **70.45 (+26.69)** |
| **Qwen3-VL-32B-Instruct**| Vanilla | 77.39 | 9.37 | 67.15 | 7.44 | 66.59 | 43.91 |
| | + Feasibility Prompt | 76.61 (-0.78) | 46.96 (+37.59) | 42.21 (-24.94) | 36.61 (+29.18) | 49.66 (-16.93) | 59.64 (+15.73) |
| | **+ CONFLICTGUARD** | 76.39 (-1.00) | **84.18 (+74.82)** | 13.26 (-53.89) | **71.40 (+63.96)** | 25.63 (-40.96) | **76.97 (+33.07)** |
| *Baselines (Vanilla)* | GPT-5 | 76.22 | 4.38 | 76.03 | 1.14 | 74.37 | 40.56 |
| | Claude Sonnet 4.6 | 69.70 | 31.46 | 46.85 | 11.50 | 70.47 | 46.16 |
| | GLM-4.5V | 74.20 | 14.20 | 69.67 | 4.40 | 71.67 | 42.64 |

### Ablation Study & Method Comparisons
Ablations and comparative experiments on Qwen3-VL-8B-Instruct and UI-TARS-1.5-7B systematically probe the indispensability of each component and contrast against alternative intervention paradigms (CoT prompting, unprompted conditional steering CAST, TF-IDF classifier, and parameter-efficient LoRA SFT).

| Model & Variant | Method Description | Feasible SR (%) ↑ | C1 SR (%) ↑ | C2 SR (%) ↑ | Overall SR (%) ↑ | Failure Analysis / Notes |
|---|---|---|---|---|---|---|
| **Qwen3-VL-8B** | **CONFLICTGUARD (Full)** | **70.78** | **68.98** | **71.17** | **70.45** | Protocol tightly coupled with gated activation steering |
| | w/o Feasibility Verification | 73.40 | 43.10 | 53.40 | 58.40 | Lacks explicit reasoning; overall SR drops 12.05% |
| | w/o Conditional Steering (Prompt-only) | 73.22 | 39.42 | 42.22 | 57.52 | Prompting alone fails to break generative action bias |
| | w/o Conditional Gating (Unconditional) | 46.20 | 71.50 | 72.30 | 58.60 | Indiscriminate refusal degrades feasible SR by 24.58% |
| | Comparison: CoT Prompt | 75.39 | 37.35 | 38.44 | 57.21 | Structured CoT still suffers from awareness-action mismatch |
| | Comparison: CAST (Steering w/o Prompt) | 71.00 | 43.19 | 53.43 | 60.07 | Weak conflict separation without prompt-side elicitation |
| | Comparison: Instruction Classifier | 72.33 | 38.67 | 22.33 | 51.92 | Surface TF-IDF fails to resolve contextual GUI mismatches |
| | Comparison: LoRA SFT (3,200 samples) | 71.62 | 88.85 | 48.61 | 69.92 | Strong in-domain C1 fit, but lags behind on C2 and transfer |
| **UI-TARS-1.5-7B** | **CONFLICTGUARD (Full)** | **76.78** | **45.99** | **42.79** | **61.04** | Substantially alleviates specialized action over-compliance |
| | w/o Feasibility Verification | 76.80 | 19.90 | 19.20 | 49.80 | Overall SR drops by 11.24% |
| | w/o Conditional Steering | 77.22 | 23.84 | 23.57 | 51.26 | Conflict success plummets back to ~23% |
| | w/o Conditional Gating (Unconditional) | 29.20 | 62.10 | 60.50 | 45.40 | Catastrophic over-refusal collapses feasible tasks by 47% |

### Key Findings
- **Severe Default Over-Compliance in GUI Agents**: Vanilla agents achieve 74%–84% on feasible tasks, yet their conflict resolution rates remain abysmal (averaging under 10%), with False Execution rates exceeding 70%. Even frontier commercial models like GPT-5 attain merely 1.14% SR on context conflicts (C2), confirming that execution bias is an endemic limitation of current MLLM agents.
- **Strict Complementarity of Protocol and Steering**: Feasibility prompting alone offers modest gains (reaching 20%–45% Conflict SR) but frequently stagnates in awareness-action mismatch. Conversely, unprompted steering lacks distinct activation separation. Gating and steering together provide the critical bridge, boosting Conflict SR across open-weight models from 6.91% to 58.63% while keeping feasible task degradation minimal (75.77% to 73.15%).
- **Robust Cross-Distribution and Long-Horizon Generalization**: In source-disjoint cross-dataset calibration (AMEX vs. AndroidControl), Qwen3-VL-8B retains 65.00%–66.43% Conflict SR (relative to 70.08% under full calibration). On the unseen external VenusBench-GD refusal grounding benchmark, refusal accuracy surges from 19.24% to 73.19% (+53.95%) with zero loss on feasible GUIOdyssey tasks (78.40% vs 78.40%). In long-horizon tasks requiring multi-step navigation before conflicts emerge, CONFLICTGUARD achieves 36.0% conflict handling versus only 2.0% for vanilla and LoRA SFT models.

## Highlights & Insights
- **Formulates a Vital Dimension of GUI Reliability**: Shifts the benchmark paradigm from exclusively assessing task completion to examining when agents should prudently abstain, providing formal taxonomy and rigorous human-verified data for safe human-agent collaboration.
- **Zero Training Overhead and Latency Penalties**: Operates entirely during inference via lightweight vector additions on selective decoder layers. Due to eliminating vacillating token generation during mismatch states, average wall-clock latency per sample actually decreases on Qwen3-VL-8B (5.26s vs. 5.76s vanilla) with fewer generated tokens (97.1 vs. 106.0).
- **Reveals Geometric Linearity of Multimodal Conflicts**: PCA variance analyses uncover that conflict signals emerge strongly in middle-to-late transformer layers (peaking around layer 27 in 8B and layers 50–55 in 32B models), proving that behavioral control in multimodal agents can be achieved via linear representation engineering.

## Limitations & Future Work
- **Dependency on Internal Activation Access**: Because CONFLICTGUARD requires intervening directly on hidden states within decoder layers, it is currently restricted to open-weight models and cannot be deployed on black-box commercial APIs.
- **Absence of Mid-Trajectory Rollback Mechanisms**: While preliminary long-horizon experiments are promising, the current framework does not address dynamic rollbacks or state reversals when actions executed in earlier steps cause irreversible environmental modifications.
- **Clarification vs. Termination Trade-offs**: In ambiguous real-world scenarios, distinguishing between hard contradictions that mandate immediate termination and subjective ambiguities that warrant conversational clarification remains an open frontier.

## Related Work & Insights
- **vs. VeriOS & VenusBench-GD**: VeriOS relies on explicit user-in-the-loop clarification queries, while VenusBench-GD examines visual refusal grounding for ungroundable targets. CONFLICTGUI unifies both semantic-logical contradictions and visual-contextual impossibilities, prompting direct task termination rather than passive visual avoidance.
- **vs. CAST (Conditional Activation Steering)**: While CAST explores conditional steering for language safety and sycophancy reduction, CONFLICTGUARD extends activation engineering into vision-language multimodal decision-making, introducing decoupled dual-condition gating tailored to multimodal action generation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering formalization of conflict-aware termination in GUI agents with an elegant, training-free activation steering formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Broad evaluation across 5 open and 3 closed-source agents, detailed ablations, representation geometry probes, and cross-benchmark transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate motivation, crisp taxonomy, rigorous mathematical formulation, and illuminating qualitative case analyses.
- Value: ⭐⭐⭐⭐⭐ Highly practical engineering methodology and vital safety contribution for deploying autonomous GUI agents in real-world environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] LifeMem: Enabling Lifelong Experience Reuse for LLM Agents via Memory Distillation](lifemem_enabling_lifelong_experience_reuse_for_llm_agents_via_memo.md)

</div>

<!-- RELATED:END -->
