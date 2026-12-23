---
title: >-
  [Paper Note] Same Signal, Opposite Meaning: Direction-Informed Adaptive Learning for LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][Adaptive Compute] Uncovers that the relationship between uncertainty signals and test-time compute utility reverses across interactive environments and model backbones, and proposes DIAL, a sparse adaptive gating framework trained via signal-agnostic counterfactual exploration that significantly advances the success-cost Pareto frontier.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Adaptive Compute"
  - "Test-time Compute"
  - "Uncertainty Gating"
  - "Simpson's Paradox"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction_informed_adaptive_learning_for_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction_informed_adaptive_learning_for_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Same Signal, Opposite Meaning: Direction-Informed Adaptive Learning for LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06908](https://arxiv.org/abs/2605.06908)  
**OpenReview**: [https://openreview.net/forum?id=QfZi417XB9](https://openreview.net/forum?id=QfZi417XB9)  
**Paper**: [https://arxiv.org/abs/2605.06908](https://arxiv.org/abs/2605.06908)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Adaptive Compute, Test-time Compute, Uncertainty Gating, Simpson's Paradox  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction_informed_adaptive_learning_for_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction_informed_adaptive_learning_for_llm_agents/)  

## TL;DR
Uncovers that the relationship between uncertainty signals and test-time compute utility reverses across interactive environments and model backbones, and proposes DIAL, a sparse adaptive gating framework trained via signal-agnostic counterfactual exploration that significantly advances the success-cost Pareto frontier.

## Background & Motivation
Large language model (LLM) agents have demonstrated substantial promise across multi-step interactive decision-making tasks, but a single forward pass often falls short when dealing with complex candidate evaluation, error recovery, or multi-step action planning. This limitation has motivated the widespread adoption of test-time compute, where external search optimizers (such as Monte Carlo rollouts, tree searches, or candidate resampling) are invoked at inference time to bolster decision quality. However, uniformly executing test-time search across all decision steps incurs prohibitive computational costs, especially since only a fraction of interaction states genuinely benefit from additional search. Consequently, adaptive gating mechanisms have emerged to selectively trigger compute based on signals such as token entropy, calibrated confidence, voting disagreement, or learned internal difficulty scores. Despite their diverse formulations, these methods universally rely on the fixed-direction assumption: that higher uncertainty, disagreement, or task difficulty monotonically indicates a higher value of additional computation.

Empirical investigations in heterogeneous agent environments reveal that this foundational assumption consistently fails. Across information retrieval, web navigation, text-based games, and code generation, the same token entropy signal exhibits contradictory utility correlations across tasks, and can even flip sign across different model backbones on the exact same task. For instance, in the fact-verification environment FEVER, entropy is negatively correlated with rollout utility under Phi-3.5, but abruptly flips to a strong positive correlation under Llama-3.1. This instability stems from a fundamental conflation between compute need and compute suitability: in states characterized by incomplete context, partial observability, or fragile grounding (intervention-unsuitable states, Type I), high uncertainty indicates a fundamental absence of reliable evidence; triggering rollouts in such states fails to resolve ambiguity and instead compounds erroneous trajectories, yielding negative utility. Conversely, in states where multiple valid pathways exist (decision-difficult states, Type D), high uncertainty signals viable alternative choices that rollouts can effectively sample and verify. Because real environments comprise a mixture of both state types whose proportion depends on what the specific backbone already encodes, the marginal correlation between signal and compute value undergoes a Simpson's paradox reversal, causing traditional fixed-direction gates to precisely trigger harmful interventions.

Addressing this structural breakdown requires reframing adaptive gating from traditional difficulty estimation or correctness calibration into an intervention-utility calibration problem. **Core idea: by gathering unbiased paired counterfactual trajectories via signal-agnostic Bernoulli exploration, constructing a candidate feature pool combining universal contextual statistics and LLM-synthesized domain signals, and fitting an $\ell_1$-regularized sparse logistic gate, DIAL automatically discovers the feature sign and utility direction for each (environment, backbone) pair with zero online LLM runtime overhead.**

## Method

### Overall Architecture
DIAL (Direction-Informed Adaptive Learning) formulates adaptive test-time compute gating as an intervention-utility prediction problem. The overall pipeline operates across three decoupled stages: First, in the signal-agnostic exploration stage (Explore), the agent interacts with the environment while triggering the optimizer via a uniform Bernoulli policy, forking the state snapshot to collect paired counterfactual outcomes between base and optimized actions without selection bias. Second, in the feature construction stage (Reason), the system extracts a set of universal context features independent of specific task domains, augmented by task-specific feature hypotheses synthesized by an LLM analyzing exploration summaries. Third, in the sparse gate learning stage (Learn), an $\ell_1$-regularized logistic regression model is trained on the binary utility labels, jointly performing feature selection and utility direction (weight sign) discovery. At test time, the gate executes only a single dot product and sigmoid evaluation to dynamically control compute invocation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Environment State s_t"] --> B["Stage 1: Signal-Agnostic Exploration<br/>Bernoulli Trigger + Forked Paired Rollouts for Unbiased Utility"]
    B --> C["Stage 2: Dual-Layer Feature Pool Construction<br/>Extract Universal Statistics + LLM Synthesized Task Features"]
    C --> D["Stage 3: Sparse Direction-Informed Learning<br/>L1 Logistic Regression Jointly Selects Features and Discovers Signs"]
    D --> E{"Online Inference Gating<br/>Single Sigmoid Evaluation Against Calibrated Threshold"}
    E -->|g=1 Trigger Compute| F["Invoke Test-Time Optimizer<br/>Multi-Candidate Rollout / Parallel Sampling"]
    E -->|g=0 Conserve Budget| G["Execute Base Policy Action a_base"]
```

### Key Designs

**1. Signal-Agnostic Paired Counterfactual Exploration: Eliminating Selection and Baseline Biases**
Prior adaptive gating methods typically gather training data conditioned on existing uncertainty triggers, inadvertently baking the assumption that high uncertainty demands computation directly into the training distribution. To ensure completely unbiased data collection, DIAL employs a uniform Bernoulli trial independent of any internal model signal: at each interaction step $t$, the agent triggers the optimizer $T$ with probability $\varepsilon_{\text{explore}}$ and plays the base policy action otherwise. When triggered, the environment state snapshot is forked, executing both the optimizer-selected action $a_T$ and the base policy action $a_B$ over truncated rollouts of horizon $H$. The counterfactual utility label is directly binarized based on relative trajectory return:

$$U_t = \mathbf{1}[V(a_T) > V(a_B)]$$

where $V(a)$ represents the expected outcome under the environment reward function. Evaluating both actions from identical initial conditions completely eliminates baseline drift and stochastic environment noise, providing an objective ground truth for learning directional semantics.

**2. Dual-Layer Candidate Feature Construction: Resolving the Insufficiency of Unidimensional Signals**
Theoretical analysis establishes that no single scalar uncertainty metric (such as entropy $\sigma$) can serve as a sufficient statistic for the value of computation (VOC), necessitating auxiliary features that correlate with the latent state regime $\tau(s) \in \{I, D\}$. DIAL constructs a rich candidate pool $\phi_{\text{cand}}(s) = \phi_{\text{univ}}(s) \cup \phi_{\text{LLM}}(s)$. The first tier comprises five universal features $\phi_{\text{univ}}$ defined identically across tasks: current episode step index `step_count` (proxying information accumulation), next-token prediction entropy `token_entropy`, retrieved item count `evidence_count`, number of valid choices `num_available_actions` (proxying decision space breadth), and termination flag `is_finish`. All universal features are derived purely from state text or standard forward passes with zero environment overhead. The second tier incorporates an LLM-synthesized feature layer $\phi_{\text{LLM}}$, where an LLM inspects a structured statistical digest of exploration data and writes a standalone Python function extracting 5 domain-specific textual cues, offering flexible representation capacity for complex domains.

**3. Signed Sparse Logistic Gating: Joint Feature Selection and Direction Discovery**
Following dataset standardization, DIAL trains an $\ell_1$-regularized logistic regression model against the binarized utility targets using cross-entropy loss. The $\ell_1$ penalty simultaneously achieves two structural objectives: it enforces exact coefficient sparsity to prune uninformative proposed signals, and its fitted parameter signs serve as an interpretable diagnostic of directional utility:

$$g(s) = \mathbf{1}\left[\text{sigmoid}\left(\mathbf{w}^{*\top}\phi(s) + b^*\right) > \tau\right]$$

A positive coefficient $w_i > 0$ indicates that feature $i$ functions as a decision-difficulty proxy (Type D), where larger feature magnitudes correlate with higher expected rollout returns. Conversely, a negative coefficient $w_i < 0$ flags an intervention-unsuitability proxy (Type I), indicating that larger values identify states where contextual support is deficient and additional search leads to negative returns. At deployment time, gating requires only evaluating the active features and computing a single sigmoid comparison against threshold $\tau$, avoiding runtime multi-sample voting (as in CATTS) or repetitive verbalized confidence queries (as in AUQ).

### Loss & Training
The offline gate is optimized using $\ell_1$-regularized binary cross-entropy:

$$\mathbf{w}^*, b^* = \arg\min_{\mathbf{w}, b} \sum_{(\phi, U) \in \mathcal{D}} \ell\left(\sigma(\mathbf{w}^\top \phi + b), U\right) + \frac{1}{C} \|\mathbf{w}\|_1$$

The regularization parameter $C$ is tuned via 5-fold cross-validation across $C \in \{0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0\}$ optimizing held-out log-loss. Exploration is conducted across $N_{\text{explore}} = 50$ episodes per environment with $\varepsilon_{\text{explore}} = 0.5$, and the deployment threshold $\tau$ defaults to 0.5. For non-stationary environments, an optional online adaptation mechanism decays an $\varepsilon$-greedy exploration rate from 0.1 to 0 over 100 deployment episodes, refitting the gate every 30 episodes on accumulated samples to track distribution shifts.

## Key Experimental Results

### Main Results
Experiments were conducted across 6 representative agent environments and 3 distinct open-weight LLM backbones (Qwen3-4B-Instruct, Phi-3.5-mini-Instruct, Llama-3.1-8B-Instruct). Baselines include CaTS, SEAG, CoRefine, CATTS, AUQ, and s1_budget, alongside the no-trigger baseline (`base_only`) and the full-compute ceiling (`always_trigger`). Performance is evaluated on Success Rate SR (%) and relative deployment Cost ($\times$base, normalized by `base_only` token consumption).

| Backbone | Environment | Best Baseline SR (%) | Best Baseline Cost | DIAL SR (%) | DIAL Cost | Key Takeaway |
|---|---|---|---|---|---|---|
| **Qwen3-4B** | HotpotQA | 95.0 ± 0.5 (AUQ) | 10.29× | **95.2 ± 0.3** | **8.02×** | Nears always-trigger (97.0%) with 22% less compute |
| | WebShop | 35.7 ± 8.3 (AUQ) | 5.83× | **43.8 ± 4.9** | **2.50×** | Outperforms always-trigger (43.0%) at less than half cost |
| | FEVER | 48.2 ± 3.6 (CaTS) | 25.48× | **49.8 ± 2.5** | **16.51×** | Substantially outperforms reversed baseline CATTS (32.2%) |
| | TWExpress | 97.5 ± 0.5 (CATTS) | 2.83× | **99.0 ± 0.3** | **1.81×** | Nears optimal ceiling (99.3%) at minimal token overhead |
| | Plancraft | 23.0 ± 2.0 (CATTS) | 6.53× | **23.3 ± 1.5** | **3.63×** | Suppresses calls in rollout-harmful setting |
| | APPS | 69.0 ± 1.3 (s1) | 2.65× | **73.0 ± 1.0** | **2.61×** | Highest accuracy at comparable low compute |
| **Phi-3.5-mini** | HotpotQA | 91.2 ± 2.9 (s1) | 5.26× | **92.3 ± 2.8** | **5.38×** | Prevents AUQ's severe collapse on small models (31.2%) |
| | WebShop | 43.0 ± 4.5 (s1) | 3.89× | **57.3 ± 1.3** | **2.56×** | Leads second-best by +14.3% with 34% cost reduction |
| | FEVER | 20.0 ± 5.4 (s1) | 8.45× | **20.5 ± 3.0** | **7.44×** | Top performance as baselines drop to 8–19% |
| | TWExpress | 93.7 ± 0.8 (s1) | 2.05× | **96.7 ± 0.8** | **1.83×** | Consistently leads the Pareto frontier |
| | Plancraft | 15.2 ± 1.3 (CoRefine) | 2.24× | **16.8 ± 0.8** | **1.33×** | Minimal cost footprint while achieving top SR |
| | APPS | 34.5 ± 0.3 (s1) | 2.93× | **36.8 ± 2.0** | **2.87×** | Demonstrates Pareto dominance across all 6 environments |
| **Llama-3.1-8B**| HotpotQA | 95.0 ± 1.5 (AUQ) | 10.54× | **95.5 ± 1.7** | **7.07×** | Superior accuracy at substantially lower token cost |
| | WebShop | 37.8 ± 4.3 (AUQ) | 4.54× | **41.7 ± 4.5** | **1.68×** | Beats second-best by ~4% while halving computation |
| | FEVER | 56.3 ± 2.3 (CaTS) | 14.82× | 54.7 ± 3.2 | 18.69× | Highly competitive against tuned calibration baselines |
| | TWExpress | 76.5 ± 0.9 (SEAG) | 3.85× | **94.8 ± 5.1** | **2.55×** | Avoids CaTS's near-complete failure (35.8%) |
| | Plancraft | 27.0 ± 1.5 (AUQ) | 8.21× | **27.0 ± 3.4** | **2.49×** | Matches top accuracy while slashing compute by ~70% |
| | APPS | 57.2 ± 1.6 (SEAG) | 4.41× | **59.7 ± 1.8** | **4.29×** | Dominates success-cost frontier |

### Ablation Study
To isolate the critical role of directional correctness, an adversarial ablation inverted the signs of all learned weights in DIAL's gate while keeping the ranking architecture and threshold intact.

| Environment | Dominant State Regime | Dominant Feature & $|\rho^*|$ | Normal DIAL SR (%) | Reversed Sign SR (%) | Degradation $\Delta$ SR (%) | Behavioral Mechanism |
|---|---|---|---|---|---|---|
| **FEVER** | Type I (Intervention-Unsuitable) | `step_count` ($0.619$) | 49.8 | 13.0 | **-36.8** | Sharp gate systematically fires on harmful negative-utility states |
| **HotpotQA** | Type I (Information Poverty) | `step_count` ($0.494$) | 95.2 | 58.2 | **-37.0** | Gate concentrates search calls on unresolvable residual uncertainty |
| **WebShop** | Mixed / Type D (Decision Choice) | `num_avail_actions` ($0.444$) | 43.8 | 20.6 | **-23.2** | Missing search on critical choices while wasting budget on trivial steps |
| **APPS** | Type D (Code Debugging) | `step_count` ($0.339$) | 73.0 | 70.5 | **-2.5** | Weaker overall signal correlation moderates reversal harm |
| **TWExpress** | Type I (Rollout-Safe Environment) | `step_count` ($0.290$) | 99.0 | 96.2 | **-2.8** | Almost all interventions help, minimizing harm from wrong direction |
| **Plancraft** | Weak (Rollout-Harmful) | `has_output` ($0.162$) | 23.3 | 20.5 | **-2.8** | Low signal magnitude causes gate to absorb behavior into bias term |

### Key Findings
- **Wrong-direction gating is actively harmful, not merely uninformative**: In strong-signal environments ($|\rho^*| > 0.4$), an inverted gate dramatically collapses performance by 23–37 percentage points. A more discriminative classifier under an inverted direction simply identifies harmful states with higher precision. For example, on Qwen3-4B in FEVER, CATTS consumes 16.46× base cost yet achieves only 32.2% SR, falling substantially below the 37.0% no-trigger baseline.
- **Model capacity cannot compensate for incorrect direction**: On HotpotQA, with the correct utility direction, a linear logistic gate, a 2-layer MLP, and a 2560-dimensional hidden-state probe all achieve near-identical performance (~95% SR). However, when the direction is inverted, the high-capacity MLP plummets to 45.3% SR (far below the wrong-direction logistic gate at 62.0%), demonstrating that directional alignment dominates parametric expressive power.
- **Trigger rates automatically adapt to rollout headroom**: Without explicit knowledge of environmental headroom, DIAL adapts its invocation frequency from 73% in rollout-safe TWExpress down to <20% in rollout-harmful Plancraft. Furthermore, in Plancraft it dynamically suppresses triggering from 49% at step 0 to under 20% in late steps, successfully protecting base policy execution.
- **Controlled information manipulation validates the Two-Source Model**: Causal interventions on HotpotQA reveal that injecting gold context (InfoRich) shifts the state mixture toward Type D, causing token entropy to become a strong positive predictor ($\rho = +0.311$); conversely, restricting evidence (InfoPoor) forces the environment into a Type I regime where `step_count` acts as a dominant negative predictor ($\rho = -0.608$).

## Highlights & Insights
- **Utility Calibration vs. Confidence Calibration**: Establishes that adaptive gating requires calibrating gating signals to the counterfactual difference in utility brought by external search, rather than calibrating confidence to action correctness or estimating raw problem difficulty.
- **Two-Source Model & Simpson's Paradox**: Provides a formal theoretical grounding demonstrating that interactive states comprise intervention-unsuitable (Type I) and decision-difficult (Type D) regimes; opposing within-regime correlations naturally create Simpson's paradox reversals across environments and backbones.
- **Zero-Overhead Practical Deployment**: By combining offline exploration with an $\ell_1$-regularized linear gate, DIAL achieves exceptional Pareto improvements across 18 evaluation settings while incurring zero extra forward passes or prompt reflections during online deployment.

## Limitations & Future Work
- **Exploration coverage in early-critical tasks**: In environments like FEVER where high-utility interventions concentrate heavily on the earliest steps, uniform Bernoulli exploration across 50 episodes may undersample critical decision points, occasionally lagging behind intensively tuned static thresholds; future work could explore curriculum-driven or step-weighted exploration.
- **Online adaptation trade-offs under distribution drift**: While $\varepsilon$-greedy exploration enables tracking non-stationary environments, exploratory overrides in Type I-dominated environments inevitably trigger harmful interventions; balancing safe exploration with dynamic tracking remains an open challenge.
- **Upper bound constrained by optimizer efficacy**: DIAL exclusively governs the invocation timing of an external optimizer; if the underlying search procedure fails to generate positive headroom across the state space, the gate can only learn to suppress invocation rather than improve base policy capabilities.

## Related Work & Insights
- **vs. CaTS / SEAG / CoRefine (Confidence & Entropy Thresholding)**: These methods hardcode the assumption that high entropy or low confidence universally justifies expanded search; DIAL proves this assumption structurally false in agent settings and learns directionality per setting to prevent catastrophic degradation.
- **vs. CATTS / AUQ (Voting Disagreement & Verbalized Reflection)**: These frameworks incur substantial per-step token overhead (K=5 voting passes or verbalized confidence queries every turn); DIAL achieves superior or matching success rates with zero runtime LLM overhead via its lightweight linear gate.
- **vs. RL / Hidden-State Difficulty Probes (AdaptThink / Thinkless)**: Existing end-to-end learned gates were validated primarily on homogeneous single-turn reasoning benchmarks (GSM8K/GPQA) where directional reversal is absent; DIAL provides the first systematic theoretical model and empirical validation of cross-setting utility reversal in multi-step agents.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the directional reversal of uncertainty signals in LLM agents, grounded in a rigorous Two-Source model and Simpson's paradox.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 6 diverse agent environments, 3 distinct LLM backbones, comprehensive sign inversions, and causal information manipulation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression connecting empirical anomalies to theoretical formulation and practical pipeline design.
- Value: ⭐⭐⭐⭐⭐ Offers crucial theoretical and practical guidance for cost-effective test-time scaling in autonomous LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] RelAgent: LLM Agents as Data Scientists for Relational Learning](https://en.papernotes.org/NeurIPS2026/llm_agent/relagent_llm_agents_as_data_scientists_for_relational_learning/)
- [\[AAAI 2026\] Physics-Informed Autonomous LLM Agents for Explainable Power Electronics Modulation Design](../../AAAI2026/llm_agent/physics-informed_autonomous_llm_agents_for_explainable_power_electronics_modulat.md)
- [\[NeurIPS 2026\] PROBE: Learning to Audit Policy Compliance in Tool-Using LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/probe_learning_to_audit_policy_compliance_in_tool_using_llm_agents/)
- [\[ACL 2026\] AdaRubric: Task-Adaptive Rubrics for Reliable LLM Agent Evaluation and Reward Learning](../../ACL2026/llm_agent/adarubric_task-adaptive_rubrics_for_reliable_llm_agent_evaluation_and_reward_lea.md)

</div>

<!-- RELATED:END -->
