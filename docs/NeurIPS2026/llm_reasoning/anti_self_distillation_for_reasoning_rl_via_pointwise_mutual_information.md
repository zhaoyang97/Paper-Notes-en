---
date: 2026-10-29
content_hash: e94bfa97bc3dafd7
description: '[NeurIPS 2026][Reasoning][Reinforcement Learning] This paper demonstrates
  that privileged on-policy self-distillation inherently amounts to conditional pointwise
  mutual information (PMI), which systematically inflates shortcut tokens and penalizes
  deliberation; to resolve this, the authors propose Anti-Self-Distillation (AntiSD)
  by ascending Jensen-Shannon divergence under an entropy-triggered gate, achieving
  2-10x training speedups and up to +11.5 pp accuracy gains over GRPO…'
tags:
- NeurIPS 2026
- Reasoning
- Reinforcement Learning
- Self-Distillation
- Pointwise Mutual Information
- Reasoning Models
- Process Reward
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/) for clean math rendering, diagrams, and cross-venue search.

# Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11609](https://arxiv.org/abs/2605.11609)  
**OpenReview**: [https://openreview.net/forum?id=m54c3b8Evb](https://openreview.net/forum?id=m54c3b8Evb)  
**Code**: [https://github.com/FloyedShen/AntiSD](https://github.com/FloyedShen/AntiSD)  
**Area**: Reasoning  
**Keywords**: Reinforcement Learning, Self-Distillation, Pointwise Mutual Information, Reasoning Models, Process Reward  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/)  

## TL;DR
This paper demonstrates that privileged on-policy self-distillation inherently amounts to conditional pointwise mutual information (PMI), which systematically inflates shortcut tokens and penalizes deliberation; to resolve this, the authors propose Anti-Self-Distillation (AntiSD) by ascending Jensen-Shannon divergence under an entropy-triggered gate, achieving 2-10x training speedups and up to +11.5 pp accuracy gains over GRPO without external models.

## Background & Motivation
Reinforcement learning from verifiable rewards (RLVR) has emerged as the premier paradigm for eliciting complex reasoning capabilities in large language models during post-training. However, reward signals in RLVR are typically sparse, trajectory-level scalars: a binary outcome per rollout provides no fine-grained credit assignment indicating which intermediate step contributed to success or failure. To address this bottleneck, conventional research paths either train external process reward models (PRMs) on dense step annotations or employ on-policy distillation (OPD) to imitate a stronger teacher. Because both routes depend strictly on costly external supervision or teacher models, on-policy self-distillation was recently proposed—allowing the model itself, conditioned on privileged context (such as verified solutions and execution feedback), to act as its own teacher and produce token-level imitation signals.

Despite its conceptual promise and empirical success on tool-use and instruction following, on-policy self-distillation exhibits puzzling and inconsistent failures in advanced mathematical reasoning. On rigorous competitive benchmarks such as AIME and HMMT, standard self-distillation frequently underperforms vanilla trajectory-level GRPO baselines, precipitating premature chain-of-thought shortening and reasoning degradation. Prior literature widely treated response shortening as benign token compression, yet the precise mechanical driver behind this degradation remained uncharacterized.

Through formal score-function differentiation and empirical analysis, this paper reveals that the token-level advantage in privileged self-distillation mathematically reduces to the conditional pointwise mutual information (PMI) between the next token and the privileged context. Conditioning on verified solutions effectively transforms the teacher into a posterior oracle: it heavily inflates confidence on structural connectives and deterministic claims already implied by the answer, while sharply deflating confidence on exploratory deliberation tokens (such as "Wait", "Let", "Maybe", and "Alternatively") that drive multi-step backtrack and search. Minimizing reverse KL divergence therefore reinforces shortcut trajectories and suppresses active exploration. The authors' angle of attack is to reverse this gradient polarity entirely. **Core idea: invert the optimization direction from divergence descent to bounded Jensen-Shannon divergence ascent (AntiSD), leveraging an asymmetrically capped f-divergence advantage to reward deliberation tokens and suppress shortcuts, stabilized by an auto-calibrated entropy-triggered gate as a drop-in replacement for self-distillation.**

## Method

### Overall Architecture
AntiSD operates as a self-contained on-policy reinforcement learning framework that eliminates the need for separate PRMs or stronger external teachers. Given a problem prompt $x$, the autoregressive model acting as the student $\pi_S$ rolls out candidate trajectories $y = (y_1, \dots, y_T)$. The verified solution and execution feedback are concatenated to form the privileged context $c$. The identical network then re-evaluates the trajectory under privileged conditioning as the teacher $\pi_T$, producing the token-level conditional PMI signal. Instead of pulling the student toward the teacher, AntiSD ascends the Jensen-Shannon divergence (JSD) between $\pi_S$ and $\pi_T$, while an entropy-based Schmitt trigger monitors teacher distribution sharpness to prevent noise explosion. The resulting bounded token-level advantage is additively combined with trajectory-level GRPO advantage to update the policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Problem x"] --> B["Student Policy Rollout<br/>Generate Trajectory y"]
    B --> C["Conditional PMI Decomposition<br/>Compute Token Delta u_t"]
    C --> D["JSD Gradient Ascent<br/>Bounded Advantage -phi(u_t)"]
    D --> E{"Entropy Gate Verification<br/>Monitor Teacher Entropy H"}
    E -->|H >= H_warm| F["Activate AntiSD Advantage<br/>Add Sequence GRPO Advantage"]
    E -->|H < tau_down| G["Deactivate AntiSD<br/>Fallback to Pure GRPO"]
    F --> H["Policy Parameter Update theta"]
    G --> H
```

### Key Designs

**1. Conditional PMI Decomposition: Exposing Shortcut Bias in Standard Self-Distillation**
Standard on-policy self-distillation augments the policy gradient loss with the per-token reverse KL divergence $\mathcal{L}_{\mathrm{SD}} = \mathbb{E}[D_{\mathrm{KL}}(\pi_S \parallel \pi_T)]$. Differentiating this objective with respect to policy parameters $\theta$ under the stop-gradient on $\pi_T$ reduces via the score-function identity strictly to:
$$
\nabla_\theta D_{\mathrm{KL}}(\pi_S(\cdot \mid x, y_{<t}) \parallel \pi_T(\cdot \mid x, y_{<t})) = -\mathbb{E}_{v \sim \pi_S}[u_v \cdot \nabla_\theta \log \pi_S(v \mid x, y_{<t})]
$$
where $u_v = \log \pi_T(v \mid x, y_{<t}) - \log \pi_S(v \mid x, y_{<t})$. Under shared parameters where $\pi_T$ simply appends privileged context $c$, applying Bayes' rule establishes that this log-ratio is exact conditional pointwise mutual information:
$$
u_t = \log \frac{\pi_\theta(y_t \mid x, c, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} = \mathrm{PMI}(y_t; c \mid x, y_{<t})
$$
This derivation explains why standard self-distillation collapses: its default token advantage $\delta_t = +u_t$ unconditionally rewards tokens whose probability is magnified by $c$ and punishes those it depresses. Once the teacher knows the correct solution, it becomes an oracle that excessively favors deterministic shortcut tokens ($u_t \gg 0$, such as "Given", "Assign", and verifiable asserts) while severely penalizing deliberation tokens ($u_t \ll 0$, such as "Wait", "Let", "Maybe", and "Alternatively") that students require to re-examine hypotheses. Furthermore, summing $u_t$ across the entire trajectory telescopes into potential-based reward shaping $\Phi_T - \Phi_0 = \log \pi_\theta(c \mid x, y) - \log \pi_\theta(c \mid x)$, guaranteeing optimal policy invariance under Ng et al. (1999) yet driving gradient steps into anti-deliberation shortcuts.

**2. JSD Gradient Ascent: Constructing Asymmetrically Bounded Counter-Advantages**
Having identified the incorrect polarity of standard self-distillation, AntiSD reverses the gradient direction from descent to ascent. However, naive ascent on reverse KL ($\delta_t = -u_t$) induces violent training instabilities. Because training rollouts are sampled from the student $\pi_S$, tokens where $\pi_S > \pi_T$ are inherently over-sampled in every mini-batch, exhibiting a heavy-tailed distribution where individual deliberation tokens reach extreme values such as $u_t \le -20$. A linear $-u_t$ reward massively inflates gradients on these outliers, destabilizing policy optimization.

To address this empirical distribution asymmetry while flipping the polarity, AntiSD ascends the symmetric Jensen-Shannon divergence (JSD) within the $f$-divergence family. With generator $f(r) = \frac{1}{2} r \log \frac{2r}{1+r} + \frac{1}{2} \log \frac{2}{1+r}$ and ratio $r = \pi_S / \pi_T = e^{-u}$, the score-function derivation yields an analytical advantage function:
$$
A_t^{\mathrm{AntiSD}} = -\varphi(u_t), \quad \text{where} \quad \varphi(u) := \frac{1}{2}(\mathrm{softplus}(u) - \log 2)
$$
The shaping function $\varphi(u)$ possesses strict monotonicity ($\varphi'(u) > 0$) and sign preservation ($\mathrm{sign}(\varphi(u)) = \mathrm{sign}(u)$). Around small $|u|$, $-\varphi(u) \approx -\frac{1}{4}u$, matching linear KL ascent. Crucially, as $u \to -\infty$ on the over-sampled deliberation side, the advantage saturates to a finite mathematical ceiling:
$$
A_t^{\mathrm{AntiSD}} \le \frac{1}{2} \log 2 \approx 0.3466
$$
This theoretical cap absorbs extreme spikes such as $u_t \le -20$, preventing over-fitting to noisy deliberation words. Conversely, on the shortcut side ($u \to +\infty$), $\varphi(u) \sim \frac{1}{2}u$ grows linearly, enforcing proportional and unyielding penalties against shortcut exploitation.

**3. Entropy-Triggered Gate Mechanism: Self-Calibrating Defense Against Mode Collapse**
Because divergence ascent is inherently non-self-terminating, an unconstrained objective risks runaway policy drift once the teacher distribution degenerates. As training proceeds, the privileged teacher can rapidly absorb the answer template, causing its probability mass to concentrate into a near-deterministic mode. When teacher entropy $H$ collapses near zero, the majority of tokens fall onto the numerical probability floor, rendering $u_t$ dominated by floating-point underflow rather than meaningful mutual information.

AntiSD addresses this by deploying an entropy-triggered Schmitt trigger gate based on median teacher token entropy $H := \mathrm{median}_{i,t} H[\pi_T(\cdot \mid x_i, y_{i,<t})]$. Over $W = 5$ warmup steps executed at $\lambda = 0$, the algorithm records the baseline median entropy $H_{\mathrm{warm}}$ and auto-calibrates the deactivation threshold $\tau_{\mathrm{down}} = 0.93 \cdot H_{\mathrm{warm}}$. The binary gate state $g \in \{0, 1\}$ updates dynamically with hysteresis:
$$
g \leftarrow \begin{cases} 
1, & \text{if } g = 0 \text{ and } H \ge H_{\mathrm{warm}} \\ 
0, & \text{if } g = 1 \text{ and } H < \tau_{\mathrm{down}} \\ 
g, & \text{otherwise} 
\end{cases}, \qquad \lambda = g \cdot \lambda_{\max}
$$
If the teacher collapses, the gate instantly zeroes out the AntiSD signal ($\lambda = 0$), seamlessly falling back to unperturbed GRPO until exploration restores teacher entropy above $H_{\mathrm{warm}}$. The universal 0.93 multiplier functions across model families without per-model manual tuning.

### Loss & Training
The combined token-level advantage $A_{i,t}$ follows an additive formulation integrating trajectory-level GRPO advantage with the AntiSD bonus:
$$
A_{i,t} = A_i^{\mathrm{seq}} - \lambda \cdot \mathrm{stopgrad}(\varphi(u_{i,t}))
$$
where $A_i^{\mathrm{seq}} = (R_i - \mu_R) / \sigma_R$ denotes the group-normalized outcome advantage ($G=8$ rollouts per prompt) and $\lambda_{\max} = 0.5$. Models are optimized on DAPO-Math-17k over 200 on-policy training steps using AdamW at a learning rate of $1 \times 10^{-6}$ within the verl framework. The maximum training sequence length is capped at 32K tokens.

## Key Experimental Results

### Main Results
AntiSD is evaluated across five language models spanning 4B to 30B parameters from the Qwen3 and Olmo-3 families. Evaluation benchmarks comprise AIME 2024/2025/2026, HMMT 2025, and MinervaMath, measuring rigorous mathematical competition performance.

| Model | Method | AIME24 (avg@32) | AIME25 (avg@32) | AIME26 (avg@32) | HMMT25 (avg@32) | Minerva (avg@4) | Average (Avg) | Speedup vs GRPO |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B** | Base | 25.5 | 21.3 | 17.0 | 10.8 | 39.0 | 22.7 | – |
| | +GRPO | 73.5 | 65.2 | 64.2 | 39.2 | 45.1 | 57.4@200 | 1.0× |
| | +SD (Default) | 40.1 | 30.5 | 26.9 | 14.9 | 40.7 | 30.6@200 | collapsed |
| | **+AntiSD (Ours)** | **78.4** | **73.4** | **73.7** | **54.4** | **48.5** | **65.7@180** | **5.0×** |
| **Qwen3-4B-IT-2507** | Base | 62.1 | 48.2 | 53.8 | 30.4 | 43.4 | 47.6 | – |
| | +GRPO | 67.8 | 57.7 | 63.5 | 34.1 | 33.2 | 51.3@200 | 1.0× |
| | +SD (Default) | 59.8 | 45.8 | 52.0 | 28.8 | 43.0 | 45.9@10 | collapsed |
| | **+AntiSD (Ours)** | **76.6** | **70.2** | **74.4** | **46.7** | **46.4** | **62.8@100** | **10.0×** |
| **Olmo3-7B-IT** | Base | 53.3 | 39.7 | 44.4 | 25.9 | 38.7 | 40.4 | – |
| | +GRPO | 57.0 | 45.3 | 52.1 | 31.2 | 29.1 | 43.0@190 | 1.0× |
| | +SD (Default) | 54.5 | 41.8 | 46.6 | 24.4 | 38.5 | 41.1@10 | collapsed |
| | **+AntiSD (Ours)** | **62.4** | **49.1** | **55.2** | **32.3** | **42.4** | **48.3@200** | **9.5×** |
| **Olmo3-7B-TK** | Base | 74.6 | 68.7 | 73.3 | 48.2 | 45.2 | 62.0 | – |
| | +GRPO | 76.5 | 71.7 | 75.3 | 50.5 | **46.4** | 64.1@80 | 1.0× |
| | +SD (Default) | 77.2 | 68.5 | 74.0 | 48.3 | 44.8 | 62.6@40 | collapsed |
| | **+AntiSD (Ours)** | **77.6** | **75.3** | **76.1** | **56.2** | 45.8 | **66.2@40** | **2.0×** |
| **Qwen3-30B-A3B** | Base | 28.1 | 22.3 | 21.8 | 11.7 | 43.5 | 25.5 | – |
| | +GRPO | 74.1 | 66.8 | 65.5 | 42.2 | 47.1 | 59.1@150 | 1.0× |
| | +SD (Default) | 40.9 | 32.5 | 34.0 | 20.9 | 44.1 | 34.5@60 | collapsed |
| | **+AntiSD (Ours)** | **79.4** | **75.6** | **74.1** | **55.2** | **49.7** | **66.8@140** | **2.9×** |

On code reasoning (Dolci-RLZero dataset), Qwen3-8B with AntiSD reaches 41.6% on HumanEval+ (+1.2% over GRPO) and 63.3% on MBPP+ (+2.3% over GRPO), confirming cross-domain generalizability.

### Ablation Study
Ablations on Qwen3-4B-IT-2507 isolate the impact of divergence choice (Div), gate threshold ($\tau_{\mathrm{down}}$), and advantage composition (Compose):

| Configuration | Div | Gate Threshold $\tau_{\mathrm{down}}$ | Composition | AIME24 | AIME25 | AIME26 | HMMT25 | Minerva | Average (Avg) | Speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| **GRPO Baseline** | – | – | – | 67.8 | 57.7 | 63.5 | 34.1 | 33.2 | 51.3@200 | 1.0× |
| **Canonical AntiSD** | **JSD** | **0.93** | **add.** | 76.6 | **70.2** | **74.4** | **46.7** | 46.4 | **62.8@100** | **10.0×** |
| Swap to reverse KL | rev. KL | 0.93 | add. | 64.1 | 49.0 | 58.9 | 32.0 | 43.7 | 49.5@10 | collapsed |
| Remove entropy gate | JSD | none | add. | 72.4 | 66.5 | 72.6 | 44.9 | 46.9 | 60.6@30 | 10.0× (transient) |
| Loosen gate threshold | JSD | 0.90 | add. | 68.8 | 56.5 | 63.1 | 39.6 | 44.6 | 54.5@20 | 10.0× |
| Tighten gate threshold | JSD | 0.95 | add. | **77.6** | 69.4 | 63.4 | 44.7 | 46.2 | 60.3@110 | 6.7× |
| Multiplicative composition | JSD | 0.93 | mult. | 70.8 | 61.5 | 67.6 | 36.6 | 46.1 | 56.5@170 | 5.0× |
| Student perplexity gate | JSD | 0.93 | add.* | 74.8 | 65.3 | 70.1 | 39.4 | **51.8** | 60.3@20* | 10.0× |

### Key Findings
- **Early Ignition and Dramatic Training Acceleration**: AntiSD matches GRPO's peak performance in $2\times$ to $10\times$ fewer training steps across all five models (e.g., reaching GRPO's 200-step accuracy in just 20 steps on Qwen3-4B-IT-2507). Dense token-level signals provide immediate gradient feedback from step 1, bypassing the slow propagation of sparse terminal rewards.
- **Substantial Accuracy Ceiling Gains**: AntiSD improves final average accuracy by +2.1 to +11.5 percentage points over GRPO across all architectures, adding +15.2 points on HMMT 2025 for Qwen3-8B and achieving +7.7 points even on the 30B MoE model (Qwen3-30B-A3B).
- **Expanded Solution Coverage Over Variance Reduction**: Inspection of pass@$k$ curves ($k=1$ to $32$) on HMMT 2025 demonstrates a persistent 7–13 point gap over GRPO. The curves do not converge at large $k$, verifying that AntiSD expands the genuine search frontier rather than collapsing rollout diversity.
- **Continual Reinforcement Beyond GRPO Saturation**: Resuming from a saturated GRPO checkpoint (step 200 on Qwen3-8B) with AntiSD yields an additional +7.6 point jump (57.4 $\to$ 65.0) in only 30 post-resume steps, nearly matching from-scratch AntiSD performance (65.7) with $6\times$ fewer steps.

## Highlights & Insights
- **Grounding Self-Distillation in Conditional PMI**: The paper formally unifies on-policy self-distillation with conditional pointwise mutual information, offering a rigorous theoretical explanation for why conditioning on privileged answers turns the self-teacher into a shortcut-biased oracle that degrades reasoning.
- **Asymmetric Boundedness via JSD Ascent**: By selecting Jensen-Shannon divergence ascent, the method ingeniously exploits the derivative shape $\varphi(u)$, providing an automatic $-\frac{1}{2}\log 2$ ceiling on the over-sampled deliberation tail while maintaining linear penalties on shortcut tokens.
- **Training-Free Intrinsic PRM Formulation**: AntiSD operates structurally as an implicit process reward model derived from the model's own posterior potential increments, completely obviating human step annotations, separate value networks, or expensive Monte Carlo tree rollouts.

## Limitations & Future Work
- **Local Gradient Derivation vs. Global Convergence**: The conditional PMI proof characterizes step-level gradient updates rather than global policy convergence under dynamic gate cycling; long-horizon theoretical dynamics remain open.
- **Generalization to Multi-Turn Agentic Environments**: Current validations focus primarily on competition math and coding; extending AntiSD to multi-turn agentic tool calling with extended environmental interaction traces requires further exploration.
- **Enriching Privileged Feedback Contexts**: The present framework relies on binary correctness strings and final solutions; incorporating structured step-level critiques or comparative rationale trees represents a promising future avenue.

## Related Work & Insights
- **vs. Standard On-Policy Self-Distillation (Zhao et al., 2026; Hübotter et al., 2026)**: Standard approaches descend reverse KL divergence, aligning optimization with the shortcut-favoring polarity of PMI; AntiSD inverts the optimization sign and ascends bounded JSD to incentivize deliberation.
- **vs. Explicit Process Reward Models (Lightman et al., 2023; Wang et al., 2024)**: Traditional PRMs require training auxiliary scoring heads on human step annotations or Monte Carlo rollouts; AntiSD derives a zero-parameter, annotation-free potential reward directly through dual-context forward passes.
- **vs. Self-Reward and Majority Voting (Zhao et al., 2025; He et al., 2026)**: Self-reward methods rely on peer agreement and suffer from mode collapse onto wrong majorities; AntiSD grounds its signal in privileged reference solutions, and ablations show that removing the privileged teacher leads to immediate policy collapse within 70 steps.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formalizes privileged self-distillation as conditional PMI, exposes its shortcut bias, and innovatively inverts the gradient direction via bounded JSD ascent.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates five models across 4B to 30B parameters on rigorous competition benchmarks with exhaustive ablations, pass@k analyses, and continual RL experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, lucid narrative progression from empirical puzzles to theoretical insight, and clean diagrammatic visualizations.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, annotation-free, drop-in replacement for self-distillation that substantially accelerates reasoning RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation](power_distribution_bridges_sampling_self-reward_rl_and_self-distillation.md)
- [\[ACL 2026\] Efficient Process Reward Modeling via Contrastive Mutual Information](../../ACL2026/llm_reasoning/efficient_process_reward_modeling_via_contrastive_mutual_information.md)
- [\[ICML 2026\] The Role of Feedback Alignment in Self-Distillation](../../ICML2026/llm_reasoning/the_role_of_feedback_alignment_in_self-distillation.md)
- [\[ICLR 2026\] SkillFactory: Self-Distillation for Learning Cognitive Behaviors](../../ICLR2026/llm_reasoning/skillfactory_self-distillation_for_learning_cognitive_behaviors.md)
- [\[ICML 2026\] Self-Play Only Evolves When Self-Synthetic Pipeline Ensures Learnable Information Gain](../../ICML2026/llm_reasoning/self-play_only_evolves_when_self-synthetic_pipeline_ensures_learnable_informatio.md)

</div>

<!-- RELATED:END -->
