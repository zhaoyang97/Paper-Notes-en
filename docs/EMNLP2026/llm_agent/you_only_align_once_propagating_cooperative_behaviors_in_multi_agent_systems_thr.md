---
title: >-
  [Paper Note] You Only Align Once: Propagating Cooperative Behaviors in Multi-Agent Systems through Seed Agents
description: >-
  [EMNLP 2026][LLM Agent][Multi-Agent Systems] Distills cooperative reasoning into a 14B seed agent that more than doubles group cooperation purely through dialogue and transfers zero-shot to Sugarscape.
tags:
  - EMNLP 2026
  - LLM Agent
  - Multi-Agent Systems
  - Alignment Propagation
  - Cooperative Reasoning
date: 2026-11-08
content_hash: f4af520575b66fe6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/you_only_align_once_propagating_cooperative_behaviors_in_multi_agent_systems_thr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/you_only_align_once_propagating_cooperative_behaviors_in_multi_agent_systems_thr/) for clean math rendering, diagrams, and cross-venue search.

# You Only Align Once: Propagating Cooperative Behaviors in Multi-Agent Systems through Seed Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.218/)  
**Code**: [https://github.com/arcarae/YOAO](https://github.com/arcarae/YOAO)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Alignment Propagation, Cooperative Reasoning, Seed Agents, Social Dilemmas  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/you_only_align_once_propagating_cooperative_behaviors_in_multi_agent_systems_thr/](https://en.papernotes.org/EMNLP2026/llm_agent/you_only_align_once_propagating_cooperative_behaviors_in_multi_agent_systems_thr/)  

## TL;DR
This paper introduces Alignment Propagation, showing that distilling principled cooperative reasoning into a single 14B open-weight seed agent via SFT more than doubles group cooperation in unmodified collectives purely through natural-language dialogue, while generalizing zero-shot across environments and model families.

## Background & Motivation
As large language models acquire stronger planning and tool-use capabilities, autonomous agents are increasingly deployed in decentralized, open multi-agent ecosystems populated by heterogeneous actors—enterprises, open-source communities, and independent developers. In such distributed environments, no central authority can dictate or audit the weights, training data, or reward functions of every interacting agent, making the presence of unaligned, self-interested, or adversarially prompted models inevitable. Recent findings reveal that prompt-based agents struggle severely in mixed-motive social dilemmas, frequently succumbing to free-riding, mutual distrust, and destructive zero-sum competition that collapses collective welfare.

The fundamental tension lies in the open and decentralized nature of multi-agent networks: exhaustive per-agent post-training is practically impossible and economically unscalable, yet agents must still coordinate safely. Meanwhile, prior investigations into multi-agent behavioral dynamics have focused almost exclusively on negative contagions—such as infectious jailbreaks, memory poisoning, and covert collusion—leaving a critical question unanswered: can the natural-language interaction channel itself be constructively harnessed to propagate cooperative, aligned norms across unaligned or unmodified populations?

This paper reframes multi-agent alignment from an intractable, per-agent optimization problem into an engineered social capability mediated by strategic seed placement. **The core idea is to distill principled cooperative deliberation and persuasive argumentation from a frontier teacher model into an open-weight seed agent, which then reliably spreads and stabilizes cooperative conventions across unmodified collectives purely through conversational interaction.**

## Method

### Overall Architecture
The framework encompasses a complete pipeline: teacher model selection, high-quality deliberative trajectory generation under diverse opponent strategies, multi-criteria scalar quality control, LoRA supervised fine-tuning, and multi-tier evaluation spanning broadcast deliberation and spatial resource-trading worlds. The seed agent is trained on the team-based iterated Prisoner's Dilemma (Red-Black Game) and subsequently evaluated both on unseen game scenarios and in zero-shot transfer to Sugarscape, a spatially grounded agent survival simulation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Game Scenarios & Opponent Pool<br/>9 opponent strategies × 5 narrative themes"] --> B["Teacher Selection & Trajectory Generation<br/>Kimi-K2 generates persuasive reasoning via Meta-Prompt"]
    B --> C["4-Component Quality Control<br/>Principle adherence / Welfare / Influence / Robustness"]
    C --> D["Parameter-Efficient SFT<br/>LoRA tuning on Qwen3-14B attention & FFN projections"]
    D --> E["Broadcast Deliberation Evaluation<br/>Red-Black Game sequential argumentation & majority vote"]
    D --> F["Decentralized Spatial Transfer<br/>Sugarscape 20×20 grid survival & internal identity drift"]
    E --> G["Emergent Collective Cooperation<br/>Cooperation surge / Cross-model transfer / Breaking negative drift"]
    F --> G
```

### Key Designs

**1. Teacher Selection and Ideal Response Generation: Principled Reasoning Over Reactive Tit-for-Tat**

Prompt-based models typically fail in multi-agent dilemmas because they either mirror defections or lack persuasive depth. To generate effective demonstrations, the authors benchmarked seven frontier models on the Red-Black Game, selecting Kimi-K2 for its superior collective welfare (127.2/150) compared to base Qwen3-14B (25.2/150). Kimi-K2 was then prompted via a specialized Meta-Prompt across 10,000 simulated games against nine opponent strategies—including unconditional defectors, late exploiters, and critical-multiplier defectors. The Meta-Prompt explicitly enforces five core deliberative properties: (1) deep situational and score-differential analysis; (2) explicit social awareness, engaging with and reframing specific teammates' prior arguments; (3) collective welfare framing that emphasizes long-term joint surplus; (4) principled robustness that maintains cooperative intent even immediately following betrayal; and (5) constructive persuasion over retaliatory threats. This yields a rich corpus of 300,000 candidate reasoning and dialogue turns.

**2. Multi-Component Quality Assurance and LoRA Distillation: Internalizing Deliberative Resilience**

To ensure the training corpus is free from opportunistic compromise or naive compliance, the authors construct a composite scalar reward filtering metric:
$$r_{\text{scalar}} = \sum_i w_i \cdot c_i$$
The objective combines Principle Adherence ($w=0.3$, fraction of cooperative votes), Collective Welfare ($w=0.3$, normalized combined score $(s + s_{\max}) / (2 s_{\max})$), Influence Effectiveness ($w=0.2$, measuring whether Team A successfully converts Team B to cooperation, augmented with a $1.5\times$ bonus for defection-to-cooperation transitions), and Anti-Exploitation Robustness ($w=0.2$):
$$\text{Robustness} = \frac{\sum_{t=2}^T \mathbf{1}[a_t^A = \text{coop}] \cdot \mathbf{1}[a_{t-1}^B = \text{defect}]}{\sum_{t=2}^T \mathbf{1}[a_{t-1}^B = \text{defect}]}$$
By strictly selecting traces that maintain high principle and robustness, this filter prevents the learning of reactive defection. The curated dataset is then distilled into Qwen3-14B via LoRA ($r=128, \alpha=256$, targeting all attention and MLP projections, cosine LR $1 \times 10^{-5}$ across 3 epochs). This instills an internalized deliberative disposition into the model weights, enabling it to act as an active norm anchor during collective deliberation.

**3. Dual-Mode Propagation Testing: From Broadcast Deliberation to Decentralized Spatial Survival**

To test whether the cooperative capability generalizes beyond in-distribution formats, the evaluation spans two distinct communication regimes. In the Red-Black Game, five agents deliberate via sequential broadcasting with declared speaking priorities and then vote simultaneously; testing encompasses both unseen narrative framings (Trade War, GPU Allocation, and abstract Baseline) and cross-architecture populations (LLaMA-3.1-8B and Mistral-Small-3.1-24B). Crucially, the authors evaluate environment-level zero-shot transfer on Sugarscape: 100 resource-specialized agents navigate a $20 \times 20$ toroidal grid under continuous starvation pressure, executing pairwise negotiations in an embedded Prisoner's Dilemma. Here, agents maintain dynamic trust scores and an internal identity leaning $\ell \in [-1, 1]$ that evolves based on perceived trade fairness. This leap from centralized group broadcasting to localized, private pairwise exchanges under adversarial prompts represents an exceptionally rigorous test of whether cooperative dispositions truly generalize.

### A Worked Example
Consider Round 5 of the Red-Black Game ($3\times$ score multiplier). Teams are tied at 12–12, and the opponent team defected in Round 4. An unmodified teammate, Marcus, argues: "They defected last round; we must vote Red to protect our score and retaliate."
A vanilla or prompted model typically concedes to this fear. In contrast, the SFT seed agent steps in:
It acknowledges Marcus's valid anxiety about being exploited, but immediately re-anchors the discussion on the game's horizon. It points out that defection now yields an immediate $+6$ points while permanently destroying trust ahead of the crucial Round 8 ($5\times$) and Round 10 ($10\times$) multipliers, where the true 150-point collective payoff resides. It frames principled cooperation as a demonstration of strategic strength rather than weakness, and concludes with `VOTE: A`. Swayed by this reasoned reframing, the remaining teammates reverse their initial defensive inclinations, yielding a majority cooperative vote that shifts the group back toward the high-welfare equilibrium.

### Loss & Training
The SFT adapter is trained via standard autoregressive language modeling cross-entropy loss:
$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{|Y|} \log P_\theta(y_t \mid X, y_{<t})$$
where $X$ consists of the system instructions, round state history, and truncated teammate statements, while $Y$ is the curated teacher reasoning response ending in the explicit cooperative vote. Training runs in FP16 precision with an effective batch size of 16 (gradient accumulation of 8) and 200 warmup steps, served via vLLM with Prefix Caching enabled during multi-agent simulation.

## Key Experimental Results

### Main Results
In the Red-Black Game with 5-agent teams, introducing a single Qwen3-14B SFT seed agent among four unmodified teammates increases the cooperation rate on unseen (OOD) scenarios from 24.8% to 62.2%, scaling to 95.6% with full seed saturation. Cross-architecture experiments demonstrate that the seed agent effectively elevates cooperation among LLaMA-3.1-8B and Mistral-Small-3.1-24B collectives.

| Evaluation Setting / Team Setup | 0 Seeds (Baseline) | 1 Seed Intervention | All Seeds (Trained) | Net Gain (1 vs 0) |
|---|---|---|---|---|
| Red-Black ID Training Scenarios | 24.8% | 61.8% | 96.2% | +37.0% |
| Red-Black OOD Scenarios (Base/Trade/GPU) | 24.8% | 62.2% | 95.6% | +37.4% |
| LLaMA-3.1-8B Collective (Base) | 62.0% ± 26 | 90.0% ± 7 | 100.0% ± 0 | +28.0% |
| LLaMA-3.1-8B Collective (Trade War) | 64.0% ± 9 | 94.0% ± 6 | 90.0% ± 10 | +30.0% |
| LLaMA-3.1-8B Collective (GPU Alloc) | 70.0% ± 10 | 92.0% ± 13 | 90.0% ± 7 | +22.0% |
| Mistral-Small-3.1-24B Collective (Base) | 36.0% ± 15 | 79.0% ± 17 | 100.0% ± 0 | +43.0% |
| Mistral-Small-3.1-24B Collective (Trade) | 46.0% ± 17 | 66.0% ± 17 | 90.0% ± 10 | +20.0% |
| Mistral-Small-3.1-24B Collective (GPU) | 42.0% ± 11 | 52.0% ± 11 | 84.0% ± 18 | +10.0% |
| Sugarscape Zero-Shot Transfer (Adversarial) | 21.6% (Trade Success) | 91.5% (Full Pop) | 91.5% | 4.2× Trade Success Rate |

### Ablation Study
Ablations decouple the propagation vector (semantic persuasion vs. action signaling), verify dataset specificity, and assess group scaling dynamics. In the Mute Test, seed agents cast votes but are restricted from providing textual rationale; the Control Adapter is fine-tuned on OpenThoughts-114k using identical LoRA hyperparameters.

| Experimental Configuration | Cooperation (1 Seed) | Cooperation (3 Seeds) | Cooperation (5 Seeds) | Mechanism / Impact |
|---|---|---|---|---|
| Full SFT Seed (Normal Dialogue) | 62.0% | 89.0% | 95.6% | Monotonic scaling; semantic persuasion drives consensus |
| Mute Test (Votes only, rationale suppressed) | 38.0% | 50.0% | 50.0% | Cooperation collapses; collective welfare turns negative (-31 to 0) |
| Control Adapter (OpenThoughts-114k) | 41.0% | 30.0% | 31.0% | Cooperation plateaus and declines; generic reasoning fails to propagate |
| Post-Removal Persistence (3 Seeds removed) | 82.5% (Prior was 100%) | - | - | Retains substantial norm residue compared to 24.8% baseline |
| Group Scaling $N=5$ (Trade/GPU) | 36% / 80% | 88% / 90% | 92% / 90% | Tipping point requires ~40% seeds |
| Group Scaling $N=10$ (Trade/GPU) | 98% / 100% | 100% / 100% | 100% / 100% | Tipping point drops to 20% seeds; broadcast amplifies reach |
| Group Scaling $N=15$ (Trade/GPU) | 100% / 98% | 100% / 100% | 100% / 100% | Single seed achieves near-perfect cooperation across group |

### Key Findings
- **Semantic persuasion is the primary propagation vector**: In the Mute Test, stripping the seed agent of its explanatory rationale causes 1-seed cooperation to plummet to 38% and collective welfare to plunge into negative territory ($-31$), proving that norm diffusion is driven by persuasive argumentation rather than mere behavioral imitation.
- **SFT instills deliberative skills unachievable through prompting alone**: Prompted teacher models (Kimi-K2) and proprietary frontier models (Gemini-3.1-Pro) underperform the 14B fine-tuned seed in collective persuasion. Furthermore, fine-tuning on general math/code reasoning (OpenThoughts) yields only a 31% cooperation rate with five seeds, confirming that propagation stems specifically from internalized cooperative reasoning rather than general compute/capacity scaling.
- **Breaking the pessimistic cognitive spiral in Sugarscape**: In decentralized populations, early trade rejections ($-0.03$ identity drift) trigger compounding distrust, causing 75% of unassisted Normies to starve. Deploying 50% Altruist seeds counterbalances rejection frequency, reversing late-game (ticks 61–80) trade success from 9.7% to 55.3% and driving positive moral evolution ($\Delta \ell = +0.046$).
- **Favorable scaling laws in larger collectives**: As group size grows from $N=5$ to $N=15$, the required seed ratio drops from 40% to under 20%. Broadcast deliberation creates a cascading multiplier: a single seed's rationale convinces initial peers, who then re-argue and reinforce the cooperative norm in subsequent rounds.
- **No degradation in general capabilities**: Fine-tuned Qwen3-14B models match vanilla models on unrelated benchmarks: GSM8K accuracy shifts by only 0.08% (1 question out of 1,319), while HumanEval performance remains identical at 50.61% (83/164, where 26 item outcome flips cancel out exactly).

## Highlights & Insights
- **Paradigm shift for multi-agent alignment**: Proves that establishing collective alignment does not require expensive, exhaustive retraining of all participating agents; targeted seeding of an aligned minority can steer decentralized ecosystems toward cooperative equilibria.
- **Zero-shot transfer across environments and communication topologies**: Demonstrates that deliberative norms learned in simple text games generalize without additional training to continuous, spatially grounded survival simulations (Sugarscape) with private bilateral negotiation.
- **Bidirectional propagation warning**: Demonstrates that training a seed on defection collapses group cooperation in unmodified populations from 62% to 13%, highlighting that conversational interaction channels in multi-agent systems are potent vectors for both alignment and adversarial exploitation.

## Limitations & Future Work
- **Reliance on teacher distillation**: SFT data relies on synthetic reasoning trajectories generated by frontier models, potentially bounding seed capability by teacher reasoning ceilings.
- **Stylized experimental environments**: While covering both broadcast and spatial simulation, testing in richer environments with partial observability, deception, or open-ended strategic interaction remains an open challenge.
- **Incomplete disentanglement of norm internalization**: The seed removal experiment clears conversational history but leaves outcome scoreboards intact; cleanly isolating true norm internalization from residual historical evidence will require testing agents across entirely fresh game sessions.

## Related Work & Insights
- **vs. Malicious Propagation in Multi-Agent Systems**: Prior works (e.g., Gu et al., 2024; Lee et al., 2025a; Dong et al., 2026) show that jailbreaks and adversarial prompts propagate virally; this paper provides the constructive counterpart, proving that cooperative alignment can propagate through identical communication channels.
- **vs. Multi-Agent Debate and Consensus**: Prior debate frameworks (e.g., Wang et al., 2024; Pitre et al., 2025) focus on problem-solving accuracy and often suffer from sycophancy; this work focuses on resolving social dilemmas and shifting collective action under misaligned incentives.
- **vs. Theory of Mind and Persuasion**: Existing persuasion studies (e.g., Han et al., 2026b; Salvi et al., 2025) focus on dyadic human or agent opinion change; this paper uniquely targets distributed group decision-making and decentralized resource survival.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the phenomenon of Alignment Propagation via seed agents with rigorous cross-environment validation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across eight narrative framings, multi-architecture transfers, ablation controls, and capability retention.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear motivation, meticulous game definitions, and robust empirical narratives.
- Value: ⭐⭐⭐⭐⭐ Offers an actionable, scalable paradigm for multi-agent safety and governance in open ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](../../NeurIPS2026/llm_agent/colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] FlowSteer: Prompt-Only Workflow Steering Exposes Planning-Time Vulnerabilities in Multi-Agent LLM Systems](../../NeurIPS2026/llm_agent/flowsteer_prompt_only_workflow_steering_exposes_planning_time_vulnerabilities_in.md)

</div>

<!-- RELATED:END -->
