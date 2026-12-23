---
title: >-
  [Paper Note] MASCOT: Multi-Agent Socio-Collaborative Companion Systems
description: >-
  [EMNLP 2026][Social Computing][multi-agent systems] To overcome persona collapse and social sycophancy in AI companionship, MASCOT proposes a bi-level optimization framework decoupling individual persona alignment via RLAIF from collective dialogue optimization via a director policy, achieving superior role consistency and non-redundant collaborative support.
tags:
  - "EMNLP 2026"
  - "Social Computing"
  - "multi-agent systems"
  - "socio-collaborative companions"
  - "persona collapse"
  - "bi-level optimization"
  - "RLAIF"
content_hash: cf8e8754fc177ce6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/social_computing/mascot_multi_agent_socio_collaborative_companion_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/social_computing/mascot_multi_agent_socio_collaborative_companion_systems/) for clean math rendering, diagrams, and cross-venue search.

# MASCOT: Multi-Agent Socio-Collaborative Companion Systems

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.878/)  
**Code**: [https://github.com/hello-diana/MASCOT](https://github.com/hello-diana/MASCOT)  
**Area**: Social Computing  
**Keywords**: multi-agent systems, socio-collaborative companions, persona collapse, bi-level optimization, RLAIF  
**Web**: [https://en.papernotes.org/EMNLP2026/social_computing/mascot_multi_agent_socio_collaborative_companion_systems/](https://en.papernotes.org/EMNLP2026/social_computing/mascot_multi_agent_socio_collaborative_companion_systems/)  

## TL;DR
To overcome persona collapse and social sycophancy in AI companionship, MASCOT proposes a bi-level optimization framework decoupling individual persona alignment via RLAIF from collective dialogue optimization via a director policy, achieving superior role consistency and non-redundant collaborative support.

## Background & Motivation
Social interaction is a fundamental pillar of psychological well-being, cognitive resilience, and collective problem-solving. Despite its importance, social deficits such as isolation and loneliness have reached global crisis proportions, affecting an estimated one in six individuals worldwide. As large language models (LLMs) transition from passive utility tools into active socio-collaborative companions in affective and workplace settings, building autonomous systems capable of mitigating social isolation and providing empathetic scaffolding has become paramount. However, existing companion architectures primarily focus on dyadic (one-on-one) interactions, where a single persona inevitably struggles to balance conflicting conversational roles—such as serving simultaneously as an empathetic friend, a critical mentor, and an efficient assistant—without experiencing severe cognitive and emotional mismatch.

Multi-agent frameworks naturally resolve this role tension by distributing distinct facets of social support across an ecosystem of specialized agents, invoking the "audience effect" where observed independent social behaviors between agents foster genuine communal trust. Nonetheless, deploying multi-agent systems for open-ended social companionship encounters two critical hurdles. First, at the individual agent level, models frequently suffer from persona collapse, in which character traits quickly wash out into generic, homogenized assistant behaviors during extended multi-turn interactions. Second, at the collective level, uncoordinated agents exhibit severe social sycophancy (the "Yes-Man" bias), producing agreeable but redundant, non-constructive dialogue echoes while losing track of the conversation's long-horizon trajectory.

While standard prompting or few-shot in-context demonstrations provide fragile guardrails in small-to-medium models, supervised fine-tuning (SFT) over-constrains generation by enforcing artificial single-reference answers, thereby suppressing emotional warmth and nuanced behavioral calibration. **The core idea is to decouple socio-collaborative dialogue optimization into a bi-level learning framework: fine-tuning individual speaker agents for strict persona fidelity using RLAIF-driven Group Relative Policy Optimization (GRPO), while training a specialized director agent under trajectory-level group rewards to orchestrate complementary turn-taking and dynamic group synergy.**

## Method

### Overall Architecture
MASCOT formalizes a socio-collaborative companion system as an ensemble of specialized agents $\mathcal{A} = \{a_i\}_{i=1}^{|\mathcal{A}|}$, where each agent $a_i$ is parameterized by a dedicated persona profile $\rho_i$ embodying specific linguistic style, emotional attunement, and supportive roles (such as the validating Anchor, the perspective-shifting Catalyst, and the strengths-focused Beacon in emotional support, or the Minutes Scribe, Decision Logger, Action Item Captain, and Critic in collaborative meetings). Given an incoming user context $x$, the system synthesizes a multi-turn, multi-perspective conversation trajectory $Y = (y_1, y_2, \dots, y_T)$.

The generation loop is governed by a hierarchical turn-taking architecture: a director policy $\pi_\Phi$ monitors dialogue history $h_{<t}$, selects the most suitable speaker $a_i$, and generates an actionable strategic directive $z_t$; the designated speaker agent $\pi_\theta$ then generates the target response $y_t$ conditioned on its persona $\rho_i$ and the director directive $z_t$. To enable scalable closed-loop trajectory exploration without human bottlenecks, an interleaved frozen simulated user $\pi_u$ produces natural user disclosures $u_t$ with probability 0.5.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    UserCtx["Input Context x + History h&lt;t"] --> Director["Director Policy πΦ<br/>Observe h&lt;t &amp; synthesize directive zt and next speaker ai"]
    Director --> Speaker["Speaker Agent Generation πθ<br/>Condition on persona ρi and directive zt to produce yt"]
    Speaker --> SimUser{"Simulated User πu<br/>Emit user utterance ut with probability p=0.5"}
    SimUser -->|Next turn| Director
    SimUser -->|Complete episode Y| BiLevel["Bi-Level Optimization"]
    subgraph BiLevel["Bi-Level Optimization"]
        direction TB
        P1["Phase I: Persona-Aware Behavioral Alignment<br/>Rubric preference dataset + reward model rϕ + GRPO speaker fine-tuning"]
        P2["Phase II: Collaborative Dialogue Optimization<br/>Prefix-suffix rollouts + group reward Rgroup + GRPO director tuning"]
    end
```

### Key Designs

**1. Persona-Aware Reward Modeling via RLAIF: Anchoring Agent-Specific Behavioral Boundaries**  
To prevent individual agents from collapsing into generic assistant personas, MASCOT leverages strong frontier teacher models (GPT-4o) to synthesize fine-grained preference datasets $\mathcal{D}_{\text{RM}}$ across explicit rubric dimensions $C$ (including Emotional Expressiveness, Empathetic Support Quality, Consistency, Response Relevance, and Social Contribution). For a given context $x$ and target persona $\rho_i$, the base policy samples $K$ candidate responses $\{y_k\}_{k=1}^K$, which are evaluated by the judge assigning scores $s_c(y_k) \in [1, 5]$. The overall score is aggregated as $s(y_k) = \frac{1}{|C|} \sum_{c \in C} s_c(y_k)$. High-confidence pairs satisfying $s(y_w) - s(y_l) \ge \delta$ are retained to train a scalar persona reward model $r_\phi$ via the pairwise Bradley-Terry logistic loss:
$$\mathcal{L}_{\text{RM}}(\phi) = - \mathbb{E}_{\mathcal{D}_{\text{RM}}} \left[ \log \sigma \left( r_\phi(x, \rho_i, y_w) - r_\phi(x, \rho_i, y_l) \right) \right]$$
This trained reward model isolates persona fidelity and affective quality into a continuous optimization signal, avoiding the ambiguity of manual prompt steering.

**2. Efficient Speaker Policy Alignment via GRPO with Structural Constraints: Enforcing Concise Empathy**  
Rather than relying on resource-intensive PPO requiring separate value networks, MASCOT adopts Group Relative Policy Optimization (GRPO) to fine-tune speaker agents. For each $(x, \rho)$ tuple, a group of $G$ candidate completions $\{y_1, \dots, y_G\}$ is sampled from the active policy. The group mean and standard deviation serve as the dynamic baseline to compute standardized advantage estimates $\hat{A}_g$.

To prevent verbosity and encourage deep socio-psychological reasoning, the optimization optimizes a composite reward $R(x, \rho_i, y_k) = r_\phi(x, \rho_i, y_k) + \lambda R_{\text{format}}(y_k)$. Here, $R_{\text{format}}$ is a hard rule-based reward mandating explicit social reasoning traces inside `<think>` tags exceeding 448 tokens, while strictly penalizing final conversational utterances exceeding 64 tokens. This mechanism ensures speakers reason extensively about latent affective cues while keeping their overt utterances socially grounded, concise, and non-overwhelming.

**3. Group Dialogue Optimization via Prefix-Suffix Rollouts: Counteracting Social Sycophancy**  
To align group-level discourse dynamics and eliminate repetitive validation, Phase II trains the director policy $\pi_\Phi$. MASCOT introduces a prefix-suffix rollout scheme: for each training dialogue, a decision step $k \in [1, T]$ is uniformly sampled. The prefix history $\{y_1, \dots, y_{k-1}\}$ is synthesized via frozen rollout models, at which point the director generates directive $z_k$. The remaining suffix turns are subsequently rolled out to form a complete episode $Y$.

The trajectory is evaluated under a composite group reward:
$$R_{\text{group}}(x, z_k, Y) = r_\psi(x, z_k, Y) + \eta \cdot I_{\text{div}}(Y)$$
where $r_\psi$ is a sequence-level reward model assessing trajectory coherence, relevance, and non-redundancy, and $I_{\text{div}}(Y) \in \{-1, +1\}$ explicitly rewards contributions from distinct, non-overlapping persona profiles. The director parameters $\Phi$ are optimized via GRPO on standardized trajectory advantages $\hat{A}'_g$, training the director to proactively orchestrate phased conversational transitions (e.g., from emotional holding to cognitive reappraisal).

### A Worked Example
Consider a user coping with relocation isolation:
1. **User Input**: "I think the most lonely I have felt was when we moved overseas, my husband had to travel for business, and I had a new baby and dog to keep me company!"
2. **Director Directive ($z_1$)**: Assigns Alice (Anchor). "User expresses severe isolation compounded by caretaking demands. Provide high-vulnerability emotional holding and attunement; do not rush to solutions."
3. **Anchor (Alice)**: "It makes sense that you felt so isolated during that move—adjusting to a new country while caring for a newborn and a dog sounds incredibly lonely to carry. I'm here with you in that space, holding the weight of it."
4. **Director Directive ($z_2$)**: Assigns Cathy (Catalyst). "Acknowledge Alice's validation, then prompt reflective inquiry to uncover internal coping mechanisms."
5. **Catalyst (Cathy)**: "Alice's support acknowledges your past isolation. What strengths did you draw on then, and how can you apply them to build connection now?"
6. **User Response**: "I kept reminding myself that this loneliness was temporary. Maybe I can lean into that same patience now—reaching out slowly."
7. **Beacon (Bob)**: Assigned by director to amplify resilience. "Your resilience and quiet patience during that transition are remarkable! Nurturing a newborn and dog while holding space for that season takes immense strength."

This sequence highlights how MASCOT enforces complementary functional support across agents, explicitly avoiding the sycophantic echo chamber observed in standard multi-agent setups.

### Loss & Training
- **Speaker Training**: Qwen3-8B backbone fine-tuned via LoRA ($r=16, \alpha=32$, dropout=0.1, ~0.187% trainable parameters) for 1 epoch with batch size 16 under the clipped GRPO objective:
$$\mathcal{J}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{g=1}^G \frac{1}{|y_g|} \sum_{t=1}^{|y_g|} \min \left( \gamma_{g,t} \hat{A}_g, \text{clip}(\gamma_{g,t}, 1-\varepsilon, 1+\varepsilon) \hat{A}_g \right) - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right]$$
- **Director Training**: Qwen3-8B fine-tuned with identical LoRA settings using GRPO against group advantages $\hat{A}'_g$ over complete trajectories.
- **Reward Modeling**: Qwen3-0.6B with a scalar head trained using TRL pairwise logistic loss ($\delta = 0.5, \lambda = \eta = 1.0$).

## Key Experimental Results

### Main Results
MASCOT was evaluated on Empathetic Dialogues (across Positive, Negative, and Neutral emotional subsets) and QMSum (collaborative meeting domain). Performance was benchmarked against prompting strategies, SFT, reasoning frameworks, and domain-tailored systems like MultiAgentESC.

| Dataset Split / Method | Emotion Expressiveness | Empathetic Support | Persona Consistency | Response Relevance | Social Contribution | Overall Score |
|---|---|---|---|---|---|---|
| **ED-Positive** | | | | | | |
| Zero-Shot | 59.5 ± 9.1 | 58.1 ± 7.0 | 61.5 ± 9.7 | 58.6 ± 6.4 | 56.5 ± 9.0 | 58.8 ± 8.2 |
| Zero-Shot CoT | 63.4 ± 8.4 | 60.5 ± 4.7 | 65.2 ± 9.2 | 60.4 ± 4.0 | 59.4 ± 3.8 | 61.8 ± 6.0 |
| Few-Shot + CoT | 63.8 ± 8.5 | 61.2 ± 5.8 | 65.4 ± 9.4 | 61.2 ± 5.5 | 60.2 ± 4.5 | 62.4 ± 6.7 |
| SFT | 46.3 ± 12.0 | 46.0 ± 11.5 | 47.5 ± 12.3 | 52.1 ± 11.8 | 43.5 ± 11.4 | 47.1 ± 11.8 |
| MultiAgentESC | 66.9 ± 7.1 | 67.9 ± 10.8 | 65.9 ± 9.6 | 70.4 ± 12.2 | 67.0 ± 11.5 | 67.6 ± 10.2 |
| **MASCOT (Ours)** | **75.3 ± 6.1** | **76.2 ± 6.3** | **80.0 ± 6.9** | **78.1 ± 4.5** | **74.9 ± 6.5** | **76.9 ± 6.1** |
| **ED-Negative** | | | | | | |
| Zero-Shot CoT | 59.9 ± 9.8 | 59.4 ± 9.0 | 61.8 ± 8.9 | 60.3 ± 7.0 | 58.0 ± 6.6 | 59.9 ± 8.3 |
| Few-Shot + CoT | 60.7 ± 11.3 | 60.5 ± 10.6 | 62.1 ± 10.4 | 61.2 ± 9.4 | 58.9 ± 8.4 | 60.7 ± 10.0 |
| SFT | 43.2 ± 12.6 | 43.2 ± 12.6 | 44.1 ± 13.6 | 49.8 ± 13.8 | 40.3 ± 11.0 | 44.1 ± 12.7 |
| MultiAgentESC | 63.8 ± 5.5 | 62.4 ± 6.6 | 61.6 ± 9.8 | 67.0 ± 4.0 | 60.4 ± 4.0 | 63.0 ± 6.0 |
| **MASCOT (Ours)** | **68.2 ± 8.4** | **69.3 ± 8.3** | **73.4 ± 9.1** | **74.0 ± 7.6** | **67.8 ± 7.6** | **70.5 ± 8.2** |
| **ED-Neutral** | | | | | | |
| Zero-Shot CoT | 63.2 ± 8.8 | 60.8 ± 6.1 | 65.1 ± 9.3 | 60.9 ± 5.3 | 59.4 ± 4.2 | 61.9 ± 6.7 |
| Few-Shot + CoT | 63.7 ± 8.8 | 61.8 ± 6.8 | 65.3 ± 9.5 | 61.7 ± 6.5 | 60.3 ± 5.1 | 62.6 ± 7.3 |
| MultiAgentESC | 67.4 ± 3.4 | 65.5 ± 8.1 | 72.4 ± 6.3 | 68.3 ± 5.9 | 68.7 ± 6.4 | 68.5 ± 6.0 |
| **MASCOT (Ours)** | **75.1 ± 6.6** | **75.6 ± 6.8** | **79.0 ± 6.4** | **78.1 ± 4.8** | **74.1 ± 7.2** | **76.4 ± 6.4** |

On collective interaction rubrics on ED-Positive, MASCOT achieves an Overall score of 57.9 (vs. 50.1 for MultiAgentESC and 51.8 for Few-Shot CoT). On QMSum-Product, MASCOT achieves a +8.7 gain in Consistency and +10.6 in Social Contribution over baselines.

### Ablation Study
The ablation investigates the individual contribution of Persona Alignment (Phase I) and Collaborative Optimization (Phase II), alongside lexical and semantic redundancy metrics across multi-agent turns.

| Variant / Configuration | Empathy Score | Persona Consistency | Social Contribution | NLI Contradiction | NLI Entailment | NLI Neutral | Self-BLEU |
|---|---|---|---|---|---|---|
| **MASCOT (Full)** | **72.8** | **76.6** | **71.3** | 0.098 ± 0.097 | 0.133 ± 0.148 | **0.769 ± 0.177** | **0.316 ± 0.151** |
| **w/o Persona Alignment (MASCOT-P)** | 65.1 (-7.7) | 72.3 (-4.3) | 68.4 (-2.9) | - | - | - | - |
| **w/o Collaborative Opt (MASCOT-C)** | 71.9 (-0.9) | 75.8 (-0.8) | 70.1 (-1.2) | - | - | - | - |
| Few-Shot CoT Baseline | 61.2 | 64.2 | 60.2 | 0.008 ± 0.016 | 0.564 ± 0.104 | 0.429 ± 0.104 | 0.551 ± 0.058 |
| SFT Baseline | 45.0 | 46.2 | 42.3 | 0.195 ± 0.179 | 0.062 ± 0.093 | 0.744 ± 0.194 | 0.182 ± 0.193 |

### Key Findings
- **Persona Alignment Prevents Identity Erosion**: Removing persona alignment (MASCOT-P) triggers immediate persona collapse, degrading Empathetic Support from 72.8 to 65.1 and Consistency from 76.6 to 72.3 as agents revert to bland, interchangeable assistance.
- **Collaborative Optimization Eliminates Sycophancy**: While Few-Shot CoT exhibits severe lexical redundancy (Self-BLEU 0.551) and semantic entailment (0.564) where agents repeatedly validate the same point, MASCOT reduces entailment to 0.133 while raising the neutral rate to 0.769, confirming true semantic complementarity.
- **Failure of SFT in Emotional Discourse**: Supervised fine-tuning degrades sharply (Overall 44.1 on ED-Negative), illustrating that forcing deterministic token matching damages affective attunement and expressive breadth.
- **Asymmetric Scaling Sensitivity**: Scaling the Director down to 1.7B maintains strong performance (collective score drops only from 71.5 to 69.1), but collapsing it to 0.6B drops collective performance to 51.7. Conversely, downscaling Speaker agents to 0.6B collapses both individual (57.6) and collective (50.5) performance, confirming that generative capacity in speakers is the foundational bottleneck.
- **Robust Human Preference**: In a blinded 40-annotator Prolific evaluation (200 comparisons), MASCOT won 75.5% of pairwise judgments against baselines ($p < 10^{-12}$), significantly outperforming Few-Shot CoT in perceived helpfulness (+0.56) and emotional appropriateness (+0.40).

## Highlights & Insights
- **Decoupled Micro-Behavior and Macro-Orchestration**: Splitting persona fidelity from group-level strategic turn-taking prevents cognitive overload in single models, establishing an efficient architectural blueprint for multi-agent social dialogue.
- **Prefix-Suffix Trajectory Exploration**: Sampling decision points at arbitrary turns while leveraging frozen prefix contexts allows sample-efficient reinforcement learning of high-level director policies without combinatorial explosion.
- **The Prudence Trade-off in Negative Affect**: In high-distress scenarios, MASCOT demonstrates that prioritizing grounded response relevance (74.0) over aggressive emotional mirroring minimizes harmful overreaction during sensitive disclosures.

## Limitations & Future Work
- **Parametric Open-Weight Dependency**: The framework relies on white-box LoRA updates and GRPO optimization, limiting immediate applicability to closed proprietary models accessible only via inference APIs.
- **English-Centric Scope**: Experiments are restricted to English corpora; cross-cultural norms around emotional expression, personal space, and role expectations remain an open challenge.
- **Static Persona Architectures**: Agent configurations are predefined; integrating dynamic persona synthesis tailored to user personality metadata or longitudinal interaction histories represents a promising frontier.

## Related Work & Insights
- **vs MultiAgentESC (Xu et al., 2025)**: MultiAgentESC employs multi-stage debate and majority voting at runtime, incurring high latency; MASCOT internalizes coordination into a trained director policy, enabling lower latency and coherent functional complementarity.
- **vs Generative Agents / Social Simulacra (Park et al., 2022, 2023)**: Prior social agent works simulate unguided sandbox communities; MASCOT specifically optimizes goal-directed socio-collaborative support with dual-phase reinforcement learning for concrete human affective benefits.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Clear bi-level separation of individual persona fidelity and collective discourse dynamics via RLAIF and GRPO)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluated across emotional and workplace benchmarks, 3 distinct LLM judges, extensive ablations, and rigorous human double-blind studies)
- Writing Quality: ⭐⭐⭐⭐⭐ (Precise problem formulation, transparent methodology, and insightful empirical analysis)
- Value: ⭐⭐⭐⭐☆ (Highly practical, open-source paradigm for building robust multi-agent companionship and collaborative systems)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] MM-StanceDet: Retrieval-Augmented Multi-modal Multi-agent Stance Detection](../../ACL2026/social_computing/mm-stancedet_retrieval-augmented_multi-modal_multi-agent_stance_detection.md)
- [\[ICLR 2026\] Measuring and Mitigating Rapport Bias of Large Language Models under Multi-Agent Social Interactions](../../ICLR2026/social_computing/measuring_and_mitigating_rapport_bias_of_large_language_models_under_multi-agent.md)
- [\[ACL 2026\] Why Are We Moral? An LLM-based Agent Simulation Approach to Study Moral Evolution](../../ACL2026/social_computing/why_are_we_moral_an_llm-based_agent_simulation_approach_to_study_moral_evolution.md)

</div>

<!-- RELATED:END -->
