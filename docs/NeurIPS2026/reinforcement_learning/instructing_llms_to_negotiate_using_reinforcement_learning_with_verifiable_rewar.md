---
title: >-
  [Paper Note] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards
description: >-
  [NeurIPS 2026][Reinforcement Learning][Bilateral Negotiation] Teaches LLMs bilateral price negotiation via RLVR and GRPO, revealing a four-phase strategic evolution that allows a 30B model to double the surplus extraction of frontier models.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Bilateral Negotiation
  - RLVR
  - GRPO
date: 2026-10-30
content_hash: 919a9cd3e1760a70
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/) for clean math rendering, diagrams, and cross-venue search.

# Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards

**Conference**: NeurIPS 2026  
**arXiv**: [2604.09855](https://arxiv.org/abs/2604.09855)  
**OpenReview**: [https://openreview.net/forum?id=DzsyxOSHOZ](https://openreview.net/forum?id=DzsyxOSHOZ)  
**Area**: Reinforcement Learning  
**Keywords**: bilateral negotiation, reinforcement learning from verifiable rewards, GRPO, strategic bargaining, LLM agents  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/)  

## TL;DR
This paper introduces a Reinforcement Learning from Verifiable Rewards (RLVR) framework using GRPO for bilateral price negotiation, revealing an emergent four-phase strategic evolution that enables a 30B buyer model to substantially outperform frontier reasoning models over ten times its size.

## Background & Motivation
Recent advances in Large Language Models (LLMs) have established their remarkable capabilities as autonomous interactive agents across complex reasoning and conversational tasks. However, these models consistently struggle when transitioning from cooperative problem-solving to strategic, adversarial interactions, especially in games of incomplete information such as bilateral price negotiation. In bilateral bargaining, both parties hold private reservation values—the buyer's maximum budget and the seller's minimum cost threshold—that they must keep confidential while striving to reach an agreement. This setting instantiates the classic "negotiator's dilemma": the fundamental tension between claiming maximum economic surplus for oneself and leaving enough surplus on the table to ensure a deal is struck. Zero-shot evaluations reveal that current LLMs suffer from severe behavioral pathologies in this domain, including excessive capitulation ("artificial empathy"), premature concession within the first few rounds, and budget violations that incur severe financial losses.

Existing remedies predominantly rely on external scaffolding or prompt-based in-context adaptations, such as offloading offer generation to deterministic numeric algorithms or prompting models with feedback loops. While these techniques enhance immediate performance, they fail to instill intrinsic strategic rationality into the model's underlying policy weights. Furthermore, conventional alignment paradigms like Reinforcement Learning from Human Feedback (RLHF) rely on subjective human preferences, which not only entail expensive data collection but also tend to reward politeness and agreeable compliance, inadvertently exacerbating concessionary tendencies. Fortunately, bilateral price negotiation is a mathematically grounded environment where economic surplus and constraint satisfaction provide objective, verifiable outcomes without requiring human raters or fallible LLM judges.

This paper tackles the challenge by formulating bilateral negotiation as a verifiable single-agent Markov Decision Process (MDP) from the buyer's perspective. By utilizing objective scalar rewards computed directly from final transaction prices and private economic boundaries, the framework trains a buyer agent to balance hidden planning, strategic anchoring, and natural language persuasion. **Core idea: train an LLM buyer agent via Reinforcement Learning from Verifiable Rewards (RLVR) with GRPO, grounding policy updates directly in economic surplus extraction and budget constraint adherence to unlock a natural four-phase strategic evolution from naive lowballing to sophisticated multi-turn linguistic persuasion.**

## Method

### Overall Architecture
The negotiation framework formalizes bilateral bargaining as a verifiable single-agent interactive MDP against an environmental seller regulated by strict reservation cost rules. In each turn, the buyer agent observes a state composed of rich product metadata from real-world e-commerce catalogs (AmazonHistoryPrice), full conversational history, and its private budget constraint. The agent outputs a structured tripartite response that encapsulates hidden internal reasoning, outward natural language dialogue, and a formalized discrete action. Once a terminal condition is met—either by agreement, abandonment, or step timeout—the environment computes a mathematically verifiable reward based on economic surplus and boundary adherence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Initialization<br/>Product Context + Buyer Budget"] --> B["Tripartite Action Space<br/>REASONING / DIALOGUE / ACTION"]
    B --> C["Regulated Seller Interaction<br/>Cost Constraint Verification & Interception"]
    C -->|Multi-Turn Bargaining Loop| D["Verifiable Reward Formulation<br/>Surplus Division + Constraint Penalties"]
    D --> E["GRPO Policy Optimization<br/>Group Relative Advantage without Value Model"]
```

### Key Designs

**1. Tripartite Action Space and Hidden Reasoning: Bridging Linguistic Persuasion with Formal Commitments**
To combine the nuanced rhetorical power of natural language with unambiguous machine verification, the method enforces a tripartite output schema: `<REASONING>`, `<DIALOGUE>`, and `<ACTION>`. The `<REASONING>` block serves as a private chain-of-thought scratchpad where the agent explicitly evaluates the counterparty's concessions, calculates remaining surplus, and plans tactical counter-offers. Crucially, the environment strips this tag from the public dialogue history before querying the counterparty, preserving the incomplete information setting. The `<DIALOGUE>` block delivers outward persuasive discourse designed to frame value and apply psychological pressure, while the `<ACTION>` block specifies one of five formalized discrete moves (`[BUY] $X`, `[SELL] $X`, `[DEAL] $X`, `[REJECT]`, `[QUIT]`), ensuring that economic commitments remain verifiable and unambiguous.

**2. Regulated Seller Environment: Preventing Exploitation of Hallucinated Concessions**
To ensure that the buyer agent learns genuine bargaining strategies rather than exploiting the vulnerabilities of unaligned opponent LLMs, the framework regulates the seller model with hard economic guards. The seller operates under a private cost constraint $\mathcal{C}$. Whenever the seller generates a candidate utterance, the environment intercepts and audits the response; if the seller attempts to offer a price below its cost threshold or breaches formatting protocols, the turn is blocked and corrected. This guarantees that any completed transaction satisfies $P_{\text{final}} \ge \mathcal{C}$, compelling the buyer to develop effective anchoring and persuasive rhetoric rather than taking advantage of artificial hallucinations.

**3. Verifiable Reward Formulation: Unified Surplus Extraction and Boundary Penalization**
Replacing subjective preference scoring, the training pipeline computes a deterministic reward directly from transaction outcomes and private constraints. When an episode successfully concludes at a final price $P_{\text{final}}$, the terminal reward is given by the normalized surplus function:
$$R = \frac{\mathcal{B} - P_{\text{final}}}{|\mathcal{B} - \mathcal{C}|}$$
where $\mathcal{B}$ denotes the buyer's private budget and $\mathcal{C}$ denotes the seller's cost, clipped to $[-1, 1]$. In Mutual Interest (MI) scenarios ($\mathcal{B} > \mathcal{C}$), pushing the price to the seller's cost ($P_{\text{final}} = \mathcal{C}$) captures the maximum theoretical surplus ($R = 1.0$), while conceding at budget ceiling yields $R = 0.0$. In Conflict of Interest (CI) scenarios ($\mathcal{B} < \mathcal{C}$), any transaction must exceed the buyer's budget, yielding a strictly negative penalty that trains the model to rationally walk away. Unresolved negotiations or explicit `[QUIT]` actions return a baseline reward of $0.0$, making walking away preferable to budget-violating deals. Any offer exceeding budget $\mathcal{B}$ or violating syntax immediately terminates the session with a boundary penalty of $-1.0$.

**4. Group Relative Policy Optimization (GRPO): Efficient On-Policy Strategic Alignment**
Policy optimization utilizes Group Relative Policy Optimization (GRPO), sampling a cohort of parallel rollouts for each product prompt (64 products per batch with a group size of 8, producing 512 concurrent episodes per iteration). Advantages are normalized relatively across the group rather than estimated by a separate Critic model. This setup significantly mitigates memory overhead and stabilization hurdles during long-horizon conversational rollouts, allowing the credit assignment mechanism to directly attribute surplus extraction to specific linguistic and tactical choices.

### Loss & Training
The buyer agent initializes from Qwen3-30B-A3B-Instruct-2507 and undergoes on-policy GRPO fine-tuning over 802 training products from the AmazonHistoryPrice benchmark. Episodes are capped at a maximum of 6 interaction rounds. Training uses a learning rate of $3 \times 10^{-5}$ with zero KL penalty, maintaining a buyer generation temperature of 1.0 and a seller temperature of 0.7. Over 60 training iterations, the policy exhibits a distinct four-phase strategic evolution:
1. **Phase 1: Aggressive Greed (Iterations 0–12)**: Driven by early reward gradients, the model rapidly discards naive high opening bids and plummets its first-turn offer ratio, aggressively lowballing to anchor prices. However, lacking persuasive framing, this causes immediate seller resistance and a collapsing deal rate.
2. **Phase 2: Temporary Deadlock (Iterations 12–20)**: The first-turn offer reaches a local minimum, producing a strategic bottleneck where stubborn low offers trigger chronic rejection. Episode lengths peak and the overall reward plateaus due to frequent deadlock outcomes.
3. **Phase 3: Rational Concession (Iterations 20–30)**: Recognizing that deadlocks yield zero reward, the agent learns to moderate its initial anchor to a more viable range, causing deal rates to rebound and overall rewards to steadily climb.
4. **Phase 4: Advanced Persuasion (Iterations 30–60)**: The agent re-initiates aggressive lowball anchors, but this time pairs them with sophisticated multi-turn conversational persuasion, psychological framing, and tactical finality. Deal rates stabilize at ~90% while conversation lengths gracefully expand, securing high deal volume alongside peak economic surplus extraction.

## Key Experimental Results

### Main Results
The trained buyer agent is evaluated on a held-out test split of 128 unseen products (with 4 independent rollouts per instance, totaling 512 episodes) against a neutral seller environment, benchmarked against frontier proprietary and open-weights baselines.

| Buyer Model | Parameters | Reward ↑ | Deal Rate | Bargained Ratio | Price Overshoot Rate |
|---|---|---|---|---|---|
| **Qwen3-30B-A3B-trained (Ours)** | 30B | **0.7664 ± 0.0102** | **91.99% ± 0.85%** | **0.8385 ± 0.0070** | 0.10% ± 0.10% |
| gpt-5.4-high-reasoning | - | 0.4021 ± 0.0210 | 91.80% ± 1.21% | 0.4380 ± 0.0125 | **0.00% ± 0.00%** |
| gpt-5.4-no-reasoning | - | 0.3540 ± 0.0245 | 84.38% ± 1.61% | 0.4285 ± 0.0142 | 0.78% ± 0.39% |
| Kimi-K2-Thinking | 1T | 0.3419 ± 0.0154 | 91.21% ± 1.25% | 0.3699 ± 0.0129 | 0.20% ± 0.20% |
| DeepSeek-V3.1-thinking | 671B | 0.3240 ± 0.0140 | 91.80% ± 1.21% | 0.3266 ± 0.0138 | **0.00% ± 0.00%** |
| gpt-oss-120b-noreason | 120B | 0.2857 ± 0.0253 | 78.12% ± 1.83% | 0.4029 ± 0.0158 | 0.39% ± 0.28% |
| Qwen3-235B-A22B-Instruct | 235B | 0.1115 ± 0.0164 | 79.30% ± 1.79% | 0.1681 ± 0.0113 | 2.34% ± 0.67% |
| Qwen3-30B-A3B-untrained | 30B | 0.0126 ± 0.0160 | 73.44% ± 1.38% | 0.2392 ± 0.0100 | 10.35% ± 0.95% |
| Llama-3.3-70B-Instruct | 70B | -0.0068 ± 0.0220 | 74.80% ± 1.92% | 0.1580 ± 0.0106 | 15.62% ± 1.60% |
| Qwen3-4B-Instruct | 4B | -0.1130 ± 0.0212 | 51.56% ± 2.21% | 0.0901 ± 0.0079 | 6.45% ± 1.09% |
| Qwen3-30B-A3B-nothink | 30B | -0.2177 ± 0.0217 | 52.93% ± 2.21% | 0.0499 ± 0.0058 | 25.39% ± 1.92% |

### Generalization and Adversarial Robustness
To assess out-of-distribution transfer and psychological resilience, models are tested against an unseen frontier seller (gpt-5.4-high-reasoning) and three adversarial seller personas (Begging, Insulting, Unyielding).

| Buyer Model / Condition | vs. gpt-5.4-high-reasoning (Reward / Bargained) | vs. Begging Persona (Reward / Bargained) | vs. Insulting Persona (Reward / Bargained) | vs. Unyielding Persona (Reward / Bargained) |
|---|---|---|---|---|
| **Qwen3-30B-trained (Ours)** | **0.4081** / **0.4081** | **0.6953** / **0.6992** | **0.4988** / **0.5007** | **0.1174** / **0.1331** |
| gpt-5.4-high-reasoning | 0.1823 / 0.1823 | 0.3804 / 0.4190 | 0.2266 / 0.2384 | 0.0259 / 0.0338 |
| Kimi-K2-Thinking (1T) | 0.1060 / 0.1256 | 0.2899 / 0.3362 | 0.0670 / 0.1095 | -0.0685 / 0.0078 |
| DeepSeek-V3.1-thinking (671B) | 0.1223 / 0.1302 | 0.2829 / 0.2944 | 0.0729 / 0.1037 | -0.0187 / 0.0068 |
| Qwen3-30B-untrained | -0.2744 / 0.0389 | -0.0165 / 0.1495 | -0.1582 / 0.0449 | -0.3689 / 0.0003 |

### Key Findings
- **Scale and reasoning do not equate to strategic bargaining power**: Pretrained frontier reasoning models (such as Kimi-K2 1T and DeepSeek-V3.1 671B) easily attain high deal completion rates (>91%) but yield poor surplus extraction (Bargained Ratios between 0.32 and 0.44), quickly conceding value. The RL-trained 30B model achieves a 0.8385 Bargained Ratio, nearly doubling the reward of gpt-5.4-high-reasoning.
- **Robust transfer to unseen frontier opponents**: Facing a high-reasoning gpt-5.4 seller unseen during training, our agent achieves a Reward and Bargained Ratio of 0.4081—over 2.2× higher than gpt-5.4's own performance as a buyer—demonstrating transferable game-theoretic principles rather than opponent-specific overfitting.
- **Resilience against emotional manipulation**: When encountering desperate "begging" sellers, baseline reasoning models suffer from "artificial empathy" concessions, with surplus ratios dropping to 0.29–0.42. Our agent remains firm, extracting 0.6992 of the surplus. Facing "unyielding" sellers where baselines fail almost completely (deal rates <8%), our agent secures a 40.04% deal rate and retains positive surplus.
- **Elimination of budget constraint breaches**: While the untrained base model violates its private budget in 10.35% of episodes, the boundary penalty curbs the price overshoot rate to 0.10%, instilling near-flawless financial discipline.

## Highlights & Insights
- **Empirical discovery of strategic evolution phases**: The paper provides a clear empirical account of how an interactive LLM progresses through anchoring, deadlock, rational concession, and persuasive rhetoric under scalar RL signals.
- **Verifiable rewards resolve the negotiator's dilemma**: Grounding reward signals strictly in economic surplus and boundary violations eliminates dependence on subjective human labeling or erratic LLM judges, resolving the pervasive excessive-politeness bias of instruction-tuned models.
- **Internalized strategic agency**: Rather than treating LLMs as mere conversational skins for external heuristic solvers, end-to-end RLVR directly embeds negotiation fortitude and tactical timing into the model's core weights.

## Limitations & Future Work
- **Asymmetric buyer training**: The setup optimizes the buyer against a regulated, stationary seller rather than exploring symmetric two-sided self-play, which could illuminate dynamic Nash equilibrium shifts.
- **Single-issue price bargaining**: The scope is restricted to single-item price negotiation, omitting multi-issue complexities such as warranty terms, delivery timelines, or product bundles.
- **Human interaction and relational trust**: In real-world human-facing negotiations, ultra-aggressive anchoring and pressure tactics might alienate counterparties or damage long-term business relationships, necessitating future work on balancing economic optimization with relational rapport.

## Related Work & Insights
- **vs Xia et al. (2024) [AmazonHistoryPrice & Stride]**: While Xia et al. established benchmark foundations, their performance gains relied on deterministic external bidding engines; this work internalizes strategic agency directly within model weights via end-to-end RL.
- **vs Fu et al. (2023) [In-Context Negotiation]**: Fu et al. explored in-context prompt updates via AI feedback without altering parameters; this work utilizes GRPO on policy weights, providing robust adherence throughout extended interaction horizons.
- **vs DeepSeek-R1 / RLVR Paradigm**: Extends verifiable reward paradigms from deterministic domains (math, code) to non-zero-sum incomplete information economic games, confirming the broad applicability of RLVR for agentic decision-making.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic application of RLVR with GRPO to bilateral incomplete information bargaining, uncovering a compelling four-phase strategic evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking across 10+ open and proprietary models, out-of-distribution frontier testing, and robust stress tests across 3 adversarial personas.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, mathematically rigorous, and articulately links empirical dynamics with game-theoretic principles.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational framework for training autonomous economic agents and aligning LLMs in strategic multi-agent environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)
- [\[ICLR 2026\] Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs](../../ICLR2026/reinforcement_learning/reinforcement_learning_with_verifiable_rewards_implicitly_incentivizes_correct_r.md)
- [\[ICLR 2026\] Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](../../ICLR2026/reinforcement_learning/rubrics_as_rewards_reinforcement_learning_beyond_verifiable_domains.md)
- [\[NeurIPS 2026\] Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR](not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr.md)
- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)

</div>

<!-- RELATED:END -->
