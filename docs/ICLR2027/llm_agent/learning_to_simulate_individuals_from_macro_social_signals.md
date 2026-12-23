---
title: >-
  [Paper Note] Learning to Simulate Individuals from Macro Social Signals
description: >-
  [ICLR 2027][LLM Agent][User Simulation] macro2mind learns transferable behavioral reasoning from prediction-market price trajectories via social behavioral decomposition and hindsight-regret GRPO, enabling zero-shot user simulation and high-quality synthetic data generation.
tags:
  - ICLR 2027
  - LLM Agent
  - User Simulation
  - Behavioral Reasoning
  - Prediction Markets
date: 2026-12-19
content_hash: fb60553d970b4b89
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/learning_to_simulate_individuals_from_macro_social_signals/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/learning_to_simulate_individuals_from_macro_social_signals/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Simulate Individuals from Macro Social Signals

**Conference**: ICLR 2027  
**arXiv**: [2610.07062](https://arxiv.org/abs/2610.07062)  
**OpenReview**: [https://openreview.net/forum?id=mMGYtEzsho](https://openreview.net/forum?id=mMGYtEzsho)  
**Area**: LLM Agent  
**Keywords**: User Simulation, Behavioral Reasoning, Prediction Markets, Theory of Mind, Curriculum RL  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/learning_to_simulate_individuals_from_macro_social_signals/](https://en.papernotes.org/ICLR2027/llm_agent/learning_to_simulate_individuals_from_macro_social_signals/)  

## TL;DR
This paper introduces `macro2mind`, which trains an LLM solely on aggregate prediction-market price trajectories via social behavioral decomposition and a hindsight-regret GRPO curriculum, inducing generalizable behavioral reasoning that transfers zero-shot to individual user simulation and downstream synthetic data generation.

## Background & Motivation
Using large language models to simulate how specific individuals respond to new situations—such as expressing opinions, making choices, or rating replies in multi-turn conversations—underpins personalized agents, social simulation, and interactive system evaluation. High-fidelity simulation requires not only static profiles and histories specifying whom to simulate, but also dynamic behavioral reasoning: predicting how an individual's internal beliefs and actions evolve in response to events and peers, a computational form of Theory of Mind. Existing training-based user simulators (such as HumanLM and OdysSim) and personalized reward models (such as P-GenRM and MRM) rely heavily on micro-level individual annotations, hitting two severe generalization bottlenecks. First, behavioral diversity is scarce: surveys only capture static snapshots, collecting temporally dense micro-level traces is expensive and privacy-sensitive, and synthetic personas lack grounding in real behavior. Second, supervising the reasoning process itself is prohibitively costly; relying on coarse behavioral labels or LLM-generated rationales encourages superficial heuristics or spurious reasoning detached from human cognition.

Prediction markets such as Polymarket and Kalshi offer a scalable alternative by continuously recording how populations react to real-world events. In economic and social theory, market prices are not abstract labels but macroscopic aggregations of heterogeneous participants interpreting news through personal priors and adapting to one another. Explaining a price jump therefore requires the exact behavioral reasoning needed for user simulation, simply run in reverse—inferring latent constituent belief updates from aggregate outcomes. Yet directly optimizing a model on market prices is not a free lunch: rewarding only the final numerical forecast invites shortcut extrapolation rather than genuine social reasoning (Challenge C1), and market trajectories are dominated by random fluctuations without explicit labels separating informative social dynamics from routine noise (Challenge C2).

To unlock macro-to-micro transfer, the paper structures the forecasting trace around explicit group dynamics while dynamically selecting transitions where latent group reasoning truly matters. **Core idea: decompose prediction-market forecasting into constituent initialization, first-order news responses, and second-order interaction aggregation, and train the policy via GRPO with a hindsight-regret and difficulty-aware curriculum so that the learned behavioral transition function transfers zero-shot to individual user simulation and synthetic data generation.**

## Method

### Overall Architecture
`macro2mind` unifies population-level market forecasting and individual-level user simulation under a single autoregressive LLM policy $\pi_\theta$. Given an observation (a market proposition, recent price history, and contemporaneous news in the macro task; or a user's persona/history and current context in the micro task), the policy produces a structured behavioral reasoning trace before outputting its prediction (next price or user response/rating). Training runs exclusively on the macro SWM-Bench dataset: after a lightweight SFT warmup to establish the reasoning format, a periodic hindsight-regret curriculum weights transitions by behavioral informativeness and current learnability, and GRPO updates the policy using outcome-grounded price rewards. At inference time, the frozen policy transfers zero-shot to individual simulation by instantiating the target user directly as a single constituent, or acts as a teacher generating synthetic individual traces to fine-tune downstream simulators.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Macro Market Observation<br/>Proposition + Price History + News"] --> B["Hindsight-Regret Curriculum & Difficulty-Aware Sampling<br/>Counterfactual Hint Regret + Trapezoidal Filter"]
    B -->|Weighted Batch Sampling| C["Social Behavioral Decomposition<br/>Constituent Init → 1st-Order → 2nd-Order Aggregation"]
    C --> D["Price Forecast & GRPO Update<br/>Format + Numerical Error + Direction Reward"]
    D -->|Policy Iteration| B
    D -->|Frozen Policy| E["Zero-Shot Individual Transfer & Synthetic Data Generation<br/>Inject User Persona/History → Simulate or Synthesize SFT Data"]
```

### Key Designs

**1. Hindsight-Regret Curriculum & Difficulty-Aware Sampling: selecting behaviorally informative and learnable market transitions amid noise**

Most market transitions are either noise-driven or trivially easy/impossible for the current policy, and GRPO's group-normalized advantages vanish when all sampled rollouts succeed or fail together. To decide where learning is most productive, `macro2mind` periodically probes a random pool of transitions. For each probed transition, the current policy sees the realized next price $y$ via a dedicated hindsight prompt and names only the key driving groups along with their qualitative direction (up or down), forming a hint $c$. Injecting $c$ into the standard prompt as an analyst insight, the policy draws $M$ hinted forecasts $\hat{y}^{\mathrm{H}}$ and $M$ unhinted forecasts $\hat{y}$, computing hindsight regret $\Delta$ and baseline win rate $p$ under a format-free forecast reward $\tilde{R}$:

$$\Delta = \mathbb{E}\big[\tilde{R}(\hat{y}^{\mathrm{H}})\big] - \mathbb{E}\big[\tilde{R}(\hat{y})\big], \quad p = \Pr\big(\tilde{R}(\hat{y}) \ge 0.5\big)$$

Positive regret $\Delta$ isolates a genuine capability gap: transitions the policy can forecast accurately once informed of the driving constituents, yet fails to anticipate on its own. Negative regret indicates a misleading self-generated hint and is floored at zero. To ensure strong within-group variance for GRPO, the authors adapt SPADE's trapezoidal difficulty filter $d(p)$ (equal to $1$ on an intermediate band $[p_{\mathrm{lo}}, p_{\mathrm{hi}}]$ and decaying linearly to $0$ toward $0$ or $1$), yielding the composite sampling weight:

$$w = \lambda_{\mathrm{reg}}\max(\Delta, 0) + \lambda_{\mathrm{diff}}\,d(p)$$

Unprobed transitions inherit the mean probed weight, while $p$ is continuously refreshed during standard GRPO steps. Because the hint $c$ is generated by the evolving policy itself, the curriculum automatically shifts toward newly learnable social dynamics as training progresses.

**2. Social Behavioral Decomposition: structuring market forecasting as a transferable belief-update chain**

Naive outcome-only optimization on market prices allows an LLM to exploit numerical extrapolation shortcuts without learning human behavioral mechanics. Rather than running an expensive multi-agent simulation with difficult credit assignment, `macro2mind` instantiates social reasoning as a single autoregressive trajectory $\tau = (\tau^{\mathrm{prop}}, \tau^{F}, \tau^{A})$ before emitting $\hat{y}$. First, in constituent initialization ($\tau^{\mathrm{prop}}$), the policy identifies representative participant groups likely to move the market and constructs a prior state (role, objectives, beliefs) for each—forcing it to learn the persona-to-behavior mapping. Second, in first-order responses ($\tau^{F}$), it predicts how each group interprets the news and updates its beliefs from its prior. Third, in second-order responses and aggregation ($\tau^{A}$), it models the most consequential cross-group interactions (such as persuasion, conformity, or contrarian betting) and aggregates the adjusted stances into the final price forecast.

Bounding the reasoning at second-order interactions captures both direct reactions to external events and mutual adaptation to peers (mirroring multi-turn dialogue replies) while keeping the autoregressive trajectory concise. Because every group shares the same transition function mapping prior state and context to belief updates and observable responses, macroscopic market rewards effectively supervise a computational form of Theory of Mind.

**3. Zero-Shot Individual Transfer & Synthetic Data Generation: reusing the shared behavioral transition function for micro-level simulation**

Macro forecasting and micro user simulation share the same underlying behavioral transition function and differ only in whether the prior state is observed. While the macro task requires inferring latent group priors, the micro task provides the target user's persona, stated views, or interaction history upfront. At inference time, `macro2mind` bypasses constituent discovery, instantiates the user directly as a single constituent, and runs the exact same reasoning prompt without any parameter updates—supporting free-text reply generation, representation rating, and multi-turn preference prediction zero-shot.

To mitigate micro-level data scarcity for downstream models, the same frozen policy also acts as a synthetic data generator. Given a training user's persona and few-shot history, it writes new scenarios across target question families (40% product pricing and 60% spanning 13 behavioral-economics families), filtered by format and held-out deduplication checks (up to 3 rounds of rejection sampling). It then performs population-anchored labeling: conditioned on the training population's empirical answer distribution under the corresponding condition, the generator answers each valid scenario $k=6$ times as the user and retains the majority first-person response only when agreement reaches at least $0.6$, exporting clean SFT pairs for a student simulator.

### A Worked Example
Consider the paper's running example of an unexpectedly low CPI inflation release. During macro training, the hindsight-regret curriculum flags the resulting jump in rate-cut probability as a high-regret transition while down-weighting routine price noise. Under social behavioral decomposition, the policy initializes three representative constituents—trading desks, sell-side analysts, and contrarian traders—predicts that trading desks immediately price in higher rate-cut odds (first order), reasons that analysts revise reports following the desks while contrarians fade the move (second order), and aggregates these positions into an upward price forecast rewarded by the realized market price. At zero-shot micro inference, given a specific small-business owner's persona, the same CPI news, and peer comments in a discussion thread, the policy skips group discovery, treats the owner as the single prior state, and applies the identical first-order news interpretation plus second-order peer adaptation to generate a context-faithful reply.

### Loss & Training
Training proceeds in two stages on `Qwen3-4B`: a lightweight SFT warmup on a small seed set of structured behavioral traces to stabilize template compliance, followed by GRPO optimization in `verl` sampling $M$ trajectories per transition with group-normalized advantages. Each output $o$ receives a weighted reward combining format compliance, numerical accuracy, and directional accuracy:

$$R(o) = \alpha_{\mathrm{fmt}} R_{\mathrm{fmt}}(o) + \alpha_{\mathrm{corr}} R_{\mathrm{corr}}(o) + \alpha_{\mathrm{dir}} R_{\mathrm{dir}}(o)$$

Here $R_{\mathrm{fmt}}(o) \in \{0,1\}$ checks that all template segments and a valid price $\hat{y}_{t+1} \in [0,1]$ are parsable (otherwise setting the remaining terms to zero), $R_{\mathrm{corr}}(o) = \exp(-|\hat{y}_{t+1} - y_{t+1}|)$ exponentially penalizes absolute error, and $R_{\mathrm{dir}}(o) = \mathbb{1}[\operatorname{sign}(\hat{y}_{t+1}-y_t) = \operatorname{sign}(y_{t+1}-y_t)]$ rewards matching the realized move direction. To decouple curriculum scoring from formatting, regret and win rate use the renormalized format-free reward $\tilde{R}(o) = \frac{\alpha_{\mathrm{corr}} R_{\mathrm{corr}}(o) + \alpha_{\mathrm{dir}} R_{\mathrm{dir}}(o)}{\alpha_{\mathrm{corr}} + \alpha_{\mathrm{dir}}} \in [0,1]$. In the synthetic-data experiment, student models (`Qwen3-4B`) are fine-tuned with LoRA (rank 16, $\alpha=32$, dropout 0.05, lr $1\times10^{-4}$, 1 epoch, global batch size 32).

## Key Experimental Results

### Main Results

**Table 1: Macro Market Forecasting on SWM-Bench** (bold: best; fine-tuned LLM baselines use 8B backbones whereas `macro2mind` uses 4B)

| Method | Polymarket MASE↓ | Polymarket MAE↓ | Polymarket DA↑ | Polymarket Corr↑ | Kalshi MASE↓ | Kalshi MAE↓ | Kalshi DA↑ | Kalshi Corr↑ |
|------|------|------|------|------|------|------|------|------|
| DLinear (Time-series) | 1.111 | 0.048 | 0.580 | 0.348 | 1.245 | 0.075 | 0.492 | -0.035 |
| PatchTST (Time-series) | 0.994 | 0.043 | 0.592 | 0.306 | 1.174 | 0.071 | 0.536 | -0.035 |
| Qwen3-4B (Prompt) | 2.297 | 0.099 | 0.584 | 0.088 | 1.848 | 0.112 | 0.559 | 0.098 |
| GPT-5.5 (Prompt) | **0.985** | **0.042** | 0.337 | 0.264 | **0.997** | **0.060** | 0.564 | **0.242** |
| LLM4TS (8B FT) | 0.993 | 0.043 | 0.589 | 0.312 | 1.125 | 0.068 | 0.554 | -0.015 |
| SWM (8B FT) | 1.141 | 0.049 | 0.535 | 0.088 | 1.013 | 0.061 | **0.589** | 0.167 |
| GRPO-8B (FT) | 1.044 | 0.045 | 0.475 | 0.012 | 1.001 | 0.060 | 0.448 | 0.031 |
| **macro2mind (4B)** | 0.999 | 0.043 | **0.674** | **0.362** | 1.088 | 0.066 | 0.569 | 0.016 |

**Table 2: Zero-Shot Transfer to Four Micro User-Simulation Benchmarks** (parentheses denote training data; Humanual scores scaled $\times 100$; bold: best among zero-shot / out-of-domain methods)

| Method | Humanual State↑ | Humanual Resp.↑ | Overton MAE↓ | Overton $\rho$↑ | PRISM MAE↓ | PRISM Acc.↑ | CAD Acc.↑ |
|------|------|------|------|------|------|------|------|
| HumanLM-SFT (Humanual in-domain) | 8.2 | 3.2 | 0.734 | 0.566 | 22.5 | 59.6 | 35.0 |
| HumanLM-GRPO (Humanual in-domain) | 12.4 | 5.3 | 0.718 | 0.576 | 21.8 | 62.6 | 39.1 |
| P-GenRM (PRISM in-domain) | 3.4 | 0.7 | 0.786 | 0.455 | 21.8 | 66.2 | 44.0 |
| MRM (per-bench in-domain) | 7.8 | 2.5 | 0.907 | 0.338 | 20.7 | 69.1 | 44.2 |
| WIMHF-RM (per-bench in-domain) | 7.9 | 2.6 | 0.859 | 0.429 | 20.7 | 69.5 | 43.6 |
| SynthesizeMe (Prompt) | 7.7 | 2.2 | 0.763 | 0.529 | 21.3 | 63.2 | 40.4 |
| History-ICL (Prompt) | 8.8 | 2.9 | 0.741 | 0.552 | **20.5** | **63.6** | **42.9** |
| Qwen3-4B (zero-shot) | 7.7 | 2.4 | 0.756 | 0.539 | 21.5 | 62.4 | 38.9 |
| GRPO-4B (SWM-Bench zero-shot) | 6.1 | 1.5 | **0.623** | 0.647 | 23.0 | 53.9 | 36.6 |
| **macro2mind (SWM-Bench zero-shot)** | **9.5** | **3.4** | 0.635 | **0.653** | 21.2 | 63.3 | 42.2 |

On Twin-2K-500 synthetic data generation, fine-tuning a `Qwen3-4B` student on `macro2mind`-generated data raises out-of-user accuracy from 44.5% to **60.0%** (+15.5 points) and in-user accuracy from 50.9% to **61.3%** (+10.4 points). By contrast, data generated by the unmodified `Qwen3-4B` backbone under the exact same pipeline yields only 46.8% (+2.3) and 53.0% (+2.1), leaving a 13.2-point advantage on unseen users attributable solely to macro market training.

### Ablation Study

**Table 3: Component Ablation on Humanual-Politics (Qwen3-4B backbone)**

| Config | Humanual State↑ | Humanual Resp.↑ | Note |
|------|------|------|------|
| Qwen3-4B (native zero-shot) | 7.7 | 2.4 | No behavioral decomposition or market training |
| Base + BR (structured prompt only) | 7.6 | — | Prompt structure alone gives no gain (Resp. not reported numerically) |
| BR-SFT | 7.5 | 1.4 | Seed SFT slightly degrades transfer |
| BR-SFT + GRPO (no curriculum) | 6.3 | 0.9 | Naive GRPO on noisy market signals hurts micro transfer |
| GRPO-4B (free-form thinking) | 6.1 | 1.5 | Exploits numerical shortcuts; out-of-domain collapse |
| **macro2mind (full model)** | **9.5** | **3.4** | Full regret + difficulty curriculum drives +25% State gain over Base+BR |

### Key Findings
- **The full curriculum is what unlocks transfer**: Adding behavioral decomposition prompts (`Base+BR`) or seed SFT (`BR-SFT`) yields no improvement, and applying GRPO without the curriculum (`BR-SFT+GRPO`) actually drops Humanual State to 6.3 and Resp. to 0.9. Only when hindsight regret and difficulty-aware sampling filter out market noise does macro RL translate into micro user-simulation gains.
- **Macro forecasting and micro simulation co-emerge during training**: Over steps 0 → 40, SWM-Bench directional accuracy climbs from 50.2% to 64.7% while zero-shot Humanual response alignment more than doubles (1.2 → 2.6). Between steps 40 and 66, market directional accuracy plateaus (64.9%), yet micro response alignment keeps rising to 3.4—nearly $3\times$ its starting point.
- **Human evaluation confirms grounded reasoning**: Across 5 annotators scoring 20 traces per model (0–100 scale), `macro2mind` achieves 72.2, far exceeding `Qwen3-4B` (47.1) and even `Qwen3.5-397B` (51.4) under the identical structural prompt, whereas an R1-style free `<think>` model scores only 18.3 due to disjointed numerical speculation. Human ratings correlate strongly with the LLM judge (Pearson $r=0.885$).
- **Stronger out-of-domain generalization than specialized simulators**: `macro2mind` outperforms Humanual-trained `HumanLM-GRPO` across all five out-of-domain metrics (e.g., 42.2% vs. 39.1% on CAD) and avoids the severe cross-benchmark collapse of PRISM-trained `P-GenRM` on Humanual (3.4 / 0.7).

## Highlights & Insights
- **Macro-to-micro distillation of Theory of Mind**: Instead of paying the cost and privacy overhead of collecting dense individual cognitive traces, `macro2mind` turns real-world prediction-market price movements into an objective, outcome-grounded training signal for human behavioral reasoning.
- **Self-generated counterfactual hints for hindsight-regret scheduling**: Asking the current policy to retrospectively identify driving groups given the realized outcome, then measuring the reward delta $\Delta$ from that hint, cleanly quantifies which examples expose missing social causal reasoning without needing a stronger external teacher—an idea directly transferable to RL data curation in financial analysis, multi-agent games, and causal reasoning.
- **Single-trajectory second-order decomposition**: Encoding constituent initialization, first-order event reaction, and second-order peer interaction in one autoregressive trace captures persuasion and herding effects while avoiding the compute cost and credit-assignment instability of explicit multi-agent rollouts.

## Limitations & Future Work
- **Single backbone family and small scale (noted by authors)**: Almost all experiments rely on `Qwen3-4B`; scaling behavior on 32B–70B models and other families (e.g., Llama-3) remains untested, and human evaluation is limited to 20 traces per model.
- **Weak Kalshi correlation and topical skew**: Although `macro2mind` reaches competitive directional accuracy on Kalshi (0.569), its Pearson correlation drops to 0.016 (far behind GPT-5.5's 0.242 and SWM's 0.167). Moreover, prediction markets skew heavily toward macroeconomic and political events (matching Humanual-Politics), leaving transfer to everyday emotional or consumer interactions less explored.
- **Broader macro signals and multi-agent deployment**: Extending the paradigm to other aggregate social signals (e.g., polling trends, social media sentiment, retail demand) and embedding the learned behavioral transition policy into long-horizon multi-agent ecosystems are promising next steps.

## Related Work & Insights
- **vs HumanLM / OdysSim (supervised micro simulators)**: These methods fit models directly on individual traces or latent state alignment, achieving high in-domain ceilings (e.g., HumanLM-GRPO's 12.4/5.3 on Humanual) at the expense of costly data collection and weaker cross-domain transfer; `macro2mind` offers a complementary macro pretraining stage that beats them out-of-domain with zero micro annotations.
- **vs History-ICL / SynthesizeMe (prompting-based simulators)**: Prompting methods keep parameters frozen and rely on retrieving past user turns or inducing textual personas; `macro2mind` upgrades the model's internal belief-update mechanism, outperforming them on Humanual and OvertonBench and remaining orthogonal to retrieval augmentation on PRISM and CAD.
- **vs OASIS / SocioVerse (bottom-up multi-agent social simulation)**: Classical social simulations run large populations of LLM agents bottom-up and only use aggregate statistics for post-hoc calibration; `macro2mind` inverts this loop by using macroscopic outcomes directly as RL rewards to train individual-level reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Learning zero-shot individual behavioral simulation from macroscopic prediction-market prices via hindsight-regret curriculum RL is highly original and conceptually crisp.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers macro forecasting, four diverse micro user-simulation benchmarks, synthetic-data student training, ablations, and human evaluation; only lacks cross-family and larger-scale backbone validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear macro–micro unified formulation, well-motivated design choices, and tight empirical storytelling throughout.
- Value: ⭐⭐⭐⭐⭐ Opens a scalable, privacy-preserving data paradigm for user simulation and social reasoning, backed by strong zero-shot transfer and a +15.5-point synthetic-data boost.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Dyna-Mind: Learning to Simulate from Experience for Better AI Agents](../../ICLR2026/llm_agent/dyna-mind_learning_to_simulate_from_experience_for_better_ai_agents.md)
- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](../../NeurIPS2026/llm_agent/consumer_search_and_social_learningin_agentic_markets.md)
- [\[ICLR 2027\] From Uncertainty to Action: Learning to Steer LLM Agents](from_uncertainty_to_action_learning_to_steer_llm_agents.md)
- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)

</div>

<!-- RELATED:END -->
