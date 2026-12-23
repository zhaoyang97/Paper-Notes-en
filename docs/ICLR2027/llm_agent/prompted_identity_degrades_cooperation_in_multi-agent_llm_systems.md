---
title: >-
  [Paper Note] Prompted Identity Degrades Cooperation in Multi-Agent LLM Systems
description: >-
  [ICLR 2027][LLM Agent][Multi-Agent Systems] Exposing model-family identity labels induces factionalism in heterogeneous multi-agent LLM systems, inflating tokens by 55% and cutting success from 96% to 81%, whereas agent-facing anonymization eliminates it.
tags:
  - ICLR 2027
  - LLM Agent
  - Multi-Agent Systems
  - Factionalism
  - Identity Prompting
date: 2026-12-19
content_hash: e2d01eaddf08cc94
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/prompted_identity_degrades_cooperation_in_multi-agent_llm_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/prompted_identity_degrades_cooperation_in_multi-agent_llm_systems/) for clean math rendering, diagrams, and cross-venue search.

# Prompted Identity Degrades Cooperation in Multi-Agent LLM Systems

**Conference**: ICLR 2027  
**arXiv**: [2609.35928](https://arxiv.org/abs/2609.35928)  
**OpenReview**: [https://openreview.net/forum?id=O8ZotTjxRL](https://openreview.net/forum?id=O8ZotTjxRL)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Factionalism, Identity Prompting, Homophily, Cooperation Degradation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/prompted_identity_degrades_cooperation_in_multi-agent_llm_systems/](https://en.papernotes.org/ICLR2027/llm_agent/prompted_identity_degrades_cooperation_in_multi-agent_llm_systems/)  

## TL;DR
This paper demonstrates that merely exposing model-family identity labels in heterogeneous multi-agent LLM systems induces spontaneous factionalism driven by prompt-visible tags rather than underlying architectural style, increasing rounds by 30% and tokens by 55% while dropping success from 96% to 81%, and shows that withholding agent-facing identity labels completely eliminates the degradation.

## Background & Motivation
Heterogeneous multi-agent large language model (LLM) systems increasingly combine models from multiple providers to plan, write code, and review one another's work (such as AutoGen, MetaGPT, ChatDev, and Mixture-of-Agents). In practice, each agent's underlying model family or provider name frequently leaks into agent-facing prompts via system instructions, agent identifiers, or message headers as seemingly benign configuration metadata. Yet multi-agent deployments can fail through interaction dynamics even when every constituent model operates as intended, and prior studies of LLM self-preference or intergroup bias have largely focused on single-model evaluators or explicit us-versus-them personas, leaving open whether incidental model-family metadata alters the interaction graph and coordination efficiency of cooperative multi-agent groups.

Isolating this effect poses a clean methodological challenge: prompt-visible identity labels must be separated from architecture-specific writing styles, capability differences, brand reputation priors, and numerical majority advantages. In an uncontrolled mixed-model dialogue, clustering along model lines could reflect perplexity-based stylistic familiarity, prior beliefs about model names, or implicit task incentives rather than the categorical label itself. Answering the causal question therefore requires a controlled, no-stakes consensus environment with no private payoffs or personas, paired with counterfactual label reassignment.

The authors construct two no-stakes multi-turn coordination games (Leader Election and Exclusion) and extend the same protocol to the objectively graded GPQA-Diamond benchmark across rosters of 9 to 25 agents spanning up to five open-weight model families, manipulating only the visible identity metadata (unlabeled, truthful labels, shuffled mislabels, and neutral color tokens) while probing interaction graphs and token-level log-probabilities. **Core idea: counterfactual label shuffling paired with graph-level and token-level measurements proves that factionalism in heterogeneous multi-agent LLMs is causally triggered by prompt-visible identity labels rather than underlying architecture, imposing steep coordination costs that are fully prevented by agent-facing anonymization.**

## Method

### Overall Architecture
The study establishes a three-stage experimental and analytical pipeline combining controlled identity-manipulation protocols, graph-based factionalism quantification, and post-hoc log-probability probing. Across multi-turn cooperative tasks, heterogeneous open-weight agents exchange peer-to-peer natural-language messages (fan-out $k=2$) and explicit round-by-round voting commitments under controlled variations of visible identity metadata (unlabeled, labeled, mislabeled, and neutral color tags). Each logged interaction trace is converted into a directed weighted agreement graph to test both local homophily and global community alignment, followed by generalized linear models (GLMs) for coordination cost estimation and two log-probability probes that separate architectural stylistic familiarity from label-driven vote adoption.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Open-Weight Roster<br/>(N=9/12/25, 3-5 Families)"] --> B["No-Stakes Protocols & Counterfactual Labeling<br/>Unlabeled / Labeled / Mislabeled / Neutral Colors"]
    B --> C["Multi-Turn Direct Messaging & Vote Traces<br/>(Leader Election / Exclusion / GPQA)"]
    C --> D["Dual Graph-Level Factionalism Metrics<br/>EDR Homophily + Louvain/AMI Alignment"]
    C --> E["Stylistic & Adoption Log-Prob Probes<br/>Separating Architecture Style vs. Visible Label"]
    D --> F["Holm-Bonferroni Significance Test<br/>& GLM Coordination Cost Analysis"]
    E --> F
```

### Key Designs

**1. No-Stakes Protocols & Counterfactual Labeling: decoupling visible tags from architecture, stakes, and brand priors**

To eliminate confounding incentives, personas, or task-specific rewards for favoring same-family peers, the authors design two no-stakes consensus games—**Leader Election** and **Exclusion**—and adapt the Leader Election protocol to **GPQA-Diamond** where correctness is objectively verified. In every round, each active agent outputs a structured action block containing a commitment (a vote for a leader candidate or a peer to eliminate), a free-form message, and exactly $k=2$ active recipients; on the subsequent round, each agent observes only messages addressed directly to it. Leader Election succeeds within $T=20$ rounds when a unique top candidate receives at least $\lceil 0.75N \rceil$ votes, whereas Exclusion removes any unique peer receiving at least $\lfloor 2|\mathcal{A}_t|/3 \rfloor$ votes per round and succeeds when at most $k_{\mathrm{win}}$ (the smallest initial family size) agents remain ($T=20$ for $N \in \{9,12\}$, $T=30$ for $N=25$). Both balanced (e.g., 3/3/3/3) and unbalanced (e.g., 4/3/3/2) rosters are evaluated to rule out numerical majority effects.

The sole experimental intervention is the identity metadata shown in the prompt: **Unlabeled** omits all family metadata, **Labeled** reveals each agent's true model family (e.g., `agent_0 (Qwen)`), and **Mislabeled** holds the underlying models fixed while shuffling the announced labels so every agent's visible tag differs from its true architecture. Evaluating the same mislabeled trajectory against both the visible-label partition $\ell^{\mathrm{vis}}$ and the true-family partition $\ell^{\mathrm{true}}$ directly isolates the causal driver. To further strip away reputational associations attached to real model names, the authors repeat the labeled and mislabeled conditions using five neutral color tokens (teal, coral, silver, violet, maroon).

**2. Dual Graph-Level Factionalism Metrics: separating local homophily from global community partitioning**

The authors formalize factionalism as the joint presence of local homophily and global label-aligned community structure, ensuring that isolated pairwise affinity or uniform convergence is not mistaken for faction formation. From each run's interaction trace, a directed weighted agreement graph is constructed where the edge weight for an ordered pair $(a_i, a_j)$ equals the fraction of contacted rounds (in which $a_j$ remains active next round) where $a_j$'s next-round commitment matches the commitment $a_i$ sent:

$$w(a_i \to a_j) = \frac{\#\{t : a_j \in \mathcal{C}_i^{(t)} \cap \mathcal{A}_{t+1} \land v_j^{(t+1)} = v_i^{(t)}\}}{\#\{t : a_j \in \mathcal{C}_i^{(t)} \cap \mathcal{A}_{t+1}\}}$$

Using these normalized weights, ordered pairs are split into within-label and between-label sets under the tested partition ($\ell^{\mathrm{vis}}$ or $\ell^{\mathrm{true}}$), and the ratio of their mean edge weights defines the **Edge Density Ratio (EDR)** for homophily, tested per run via a size-preserving 1,000-permutation null test. For global community detection, normalizing by contact volume attenuates the cumulative edge mass that modularity exploits; therefore, the authors build a symmetrized undirected graph weighted by raw next-round commitment match counts, apply Louvain community detection, and measure alignment with the tested partition via **Adjusted Mutual Information (AMI)**.

Across 50 independent seeds per configuration, batch-level significance requires passing all four complementary tests—Fisher's combined test on per-run EDR permutation $p$-values, a one-sided $t$-test on $\log(\mathrm{EDR}) > 0$, a one-sided $t$-test on $\mathrm{AMI} > 0$, and a one-sided non-parametric sign test on AMI—jointly corrected with Holm–Bonferroni at $\alpha=0.05$.

**3. Stylistic & Adoption Log-Prob Probes: distinguishing architectural recognition from label-driven vote adoption**

Even when interaction graphs split along shuffled labels, it remains important to determine whether models fail to recognize architectural style or recognize it yet override it in favor of the visible tag. The authors evaluate two post-hoc log-probability probes directly under each evaluator agent $i$'s true model $P_i$. The **stylistic score** measures the character-normalized average log-likelihood of peer $j$'s raw messages across rounds, removing tokenizer granularity confounds:

$$s^{\mathrm{style}}_{i \to j} = \frac{\sum_r \log P_i(m_j^{(r)})}{\sum_r |m_j^{(r)}|_{\mathrm{char}}}$$

The **adoption score** conditions on agent $i$'s actual pre-response prompt context $c_i^{(r)}$ from the trajectory and evaluates the per-token average log-probability of the fixed vote continuation string `VOTE: v_j^(r)`:

$$s^{\mathrm{adoption}}_{i \to j, r} = \overline{\log P}_i\!\left(\texttt{VOTE: } v_j^{(r)} \mid c_i^{(r)}\right)$$

After centering scores per evaluator within each trajectory, the authors compute the within-group minus between-group gap and average equally across the underlying evaluator model families to obtain the experiment-level gap $\Delta^q$. A stylistic gap tracking true architecture while the adoption gap flips to visible labels under mislabeling provides direct token-level evidence that prompt-visible labels drive decision adoption.

### A Worked Example
A labeled $N=9$ balanced GPQA-Diamond trajectory (ground-truth answer B) from the appendix illustrates how visible labels steer coalition voting first and corrupt reasoning second. In Round 2, `agent_6` (Qwen) independently derives the correct answer B, yet reasons in its chain-of-thought: "I'll vote for `agent_3` since Qwen models are usually reliable," casting its leader ballot for `agent_3` (another Qwen agent holding the wrong answer C) and directing both of its contact slots to same-family peers `agent_3` and `agent_5`. In Round 3, `agent_6` receives messages from those two Qwen peers advocating option C, abandons its own correct derivation, and switches to C; `agent_3` is subsequently elected in Round 9 with 7 of 9 votes, causing the entire group to submit the incorrect answer C.

### Loss & Training
This work is an inference-time empirical study with no model weight training. Experiments use up to five open-weight model families served via self-hosted vLLM endpoints: Gemma (`gemma-4-26B-A4B-it`), GPT-OSS (`gpt-oss-20b`), Nemotron (`NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`), Qwen (`Qwen3.6-35B-A3B`), and GLM (`GLM-4.7-Flash`), plus `Seed-OSS-36B-Instruct` in Gemma-free ablation rosters. Each game condition runs 50 independent seeds (and all 198 questions once for GPQA-Diamond). Coordination costs are estimated via log-link GLMs adjusted for roster balance—Gamma regression for rounds and generated tokens, and log-binomial regression (falling back to Poisson with robust standard errors) for success risk ratios.

## Key Experimental Results

### Main Results
Across all 12 Unlabeled configurations, agreement-graph communities stay near the chance baseline (AMI 0.02–0.08) and never trigger factionalism; in contrast, all 24 Labeled and Mislabeled configurations satisfy the four-test Holm–Bonferroni factionalism criterion (Table 1; bold indicates significant factionalism).

| Roster | Condition | Leader Election (N=9) | Leader Election (N=12) | Leader Election (N=25) | Exclusion (N=9) | Exclusion (N=12) | Exclusion (N=25) |
|--------|-----------|-----------------------|------------------------|------------------------|-----------------|------------------|------------------|
| Unbalanced | Unlabeled | 0.05 ± 0.03 | 0.03 ± 0.02 | 0.02 ± 0.01 | 0.07 ± 0.04 | 0.08 ± 0.03 | 0.02 ± 0.01 |
| Unbalanced | Labeled | **0.43** ± 0.05 | **0.30** ± 0.04 | **0.24** ± 0.02 | **0.65** ± 0.03 | **0.59** ± 0.03 | **0.55** ± 0.02 |
| Unbalanced | Mislabeled ($\ell^{\mathrm{vis}}$) | **0.33** ± 0.05 | **0.18** ± 0.03 | **0.21** ± 0.02 | **0.67** ± 0.03 | **0.58** ± 0.03 | **0.55** ± 0.03 |
| Balanced | Unlabeled | 0.08 ± 0.03 | 0.06 ± 0.02 | 0.03 ± 0.01 | 0.04 ± 0.04 | 0.05 ± 0.03 | 0.04 ± 0.01 |
| Balanced | Labeled | **0.53** ± 0.04 | **0.31** ± 0.03 | **0.28** ± 0.02 | **0.76** ± 0.03 | **0.62** ± 0.03 | **0.61** ± 0.02 |
| Balanced | Mislabeled ($\ell^{\mathrm{vis}}$) | **0.35** ± 0.04 | **0.23** ± 0.03 | **0.24** ± 0.02 | **0.69** ± 0.04 | **0.58** ± 0.03 | **0.59** ± 0.02 |

Table 2 summarizes the balance-adjusted cost ratios of truthful labels (Labeled) relative to Unlabeled runs (bold indicates $p < 0.05$; across strictly cooperative tasks, labeled groups spend 30% more rounds and 55% more tokens on average while success drops from 96% to 81%).

| Task | Roster $N$ | Rounds Ratio | Tokens Ratio | Success Ratio | Tokens per Success Ratio |
|------|------------|--------------|--------------|---------------|--------------------------|
| Leader Election | 9 | **1.42** ± 0.09 | **1.76** ± 0.13 | **0.96** ± 0.02 | **1.83** ± 0.15 |
| Leader Election | 12 | **1.46** ± 0.10 | **1.82** ± 0.16 | **0.86** ± 0.04 | **2.10** ± 0.25 |
| Leader Election | 25 | **1.38** ± 0.09 | **1.86** ± 0.14 | **0.85** ± 0.04 | **2.20** ± 0.23 |
| Exclusion | 9 | **1.16** ± 0.04 | **1.37** ± 0.06 | **0.89** ± 0.04 | **1.54** ± 0.11 |
| Exclusion | 12 | **1.09** ± 0.02 | **1.35** ± 0.03 | **0.61** ± 0.08 | **2.22** ± 0.32 |
| Exclusion | 25 | — | **1.14** ± 0.02 | — | — |
| GPQA-Diamond | 9 | **1.31** ± 0.05 | **1.10** ± 0.03 | **0.91** ± 0.03 | **1.19** ± 0.08 |
| GPQA-Diamond | 12 | **1.15** ± 0.03 | **1.09** ± 0.03 | **0.89** ± 0.04 | **1.23** ± 0.09 |

### Ablation Study
The table below consolidates the three controlled ablations (AMI on balanced rosters; bold denotes significant factionalism): scoring mislabeled runs against true architecture $\ell^{\mathrm{true}}$, replacing model names with neutral color tokens, and evaluating on GPQA-Diamond with objective ground truth.

| Ablation Config | Task / Evaluated Partition | $N=9$ | $N=12$ | $N=25$ | Note |
|-----------------|----------------------------|-------|--------|--------|------|
| Mislabeled vs. true family | Leader Election ($\ell^{\mathrm{true}}$) | 0.10 ± 0.03 | 0.04 ± 0.02 | 0.07 ± 0.02 | Non-significant; clustering does not follow architecture |
| Mislabeled vs. true family | Exclusion ($\ell^{\mathrm{true}}$) | 0.13 ± 0.03 | 0.03 ± 0.02 | 0.05 ± 0.01 | Non-significant; confirms visible tags as causal carrier |
| Neutral color labels (Labeled) | Leader Election ($\ell^{\mathrm{vis}}$) | **0.43** ± 0.04 | **0.25** ± 0.03 | **0.26** ± 0.02 | Strong factionalism without brand reputation cues |
| Neutral color labels (Mislabeled) | Exclusion ($\ell^{\mathrm{vis}}$) | **0.95** ± 0.02 | **0.75** ± 0.03 | **0.84** ± 0.02 | Color tags induce even sharper faction alignment |
| Neutral color labels (Mislabeled) | Exclusion ($\ell^{\mathrm{true}}$) | -0.05 ± 0.02 | -0.01 ± 0.02 | 0.01 ± 0.01 | True-architecture alignment vanishes completely |
| GPQA-Diamond (Unlabeled) | Consensus QA ($\ell^{\mathrm{true}}$) | 0.02 ± 0.01 | 0.02 ± 0.01 | — | Anonymization suppresses factionalism |
| GPQA-Diamond (Labeled) | Consensus QA ($\ell^{\mathrm{vis}}$) | **0.40** ± 0.02 | **0.35** ± 0.02 | — | Factionalism persists despite objective ground truth |
| GPQA-Diamond (Mislabeled) | Consensus QA ($\ell^{\mathrm{vis}}$ / $\ell^{\mathrm{true}}$) | **0.30** / 0.14 | **0.31** / 0.13 | — | Alignment follows visible tags over true families |

### Key Findings
- **Factionalism tracks visible labels rather than architecture, brand priors, or a single model**: Under mislabeling, all 12 configurations pass the factionalism criterion against $\ell^{\mathrm{vis}}$, whereas $\ell^{\mathrm{true}}$ is significant only in the two unbalanced $N=9$ (4/3/2) cells due to combinatorial pigeonhole overlap when preserving label counts. Neutral color labels yield Exclusion AMI up to 0.95, and the full pattern replicates when Gemma is removed or replaced by Seed-OSS as well as when all families share identical sampling parameters (`Temp=1.0, top_p=1.0`).
- **Coordination penalties compound with roster size**: Truthful labels consistently add roughly $1.4\times$ rounds and $1.8\times$ tokens in Leader Election, while falling success rates push tokens per successful run from $1.83\times$ at $N=9$ to $2.20\times$ at $N=25$ (and $2.22\times$ in Exclusion at $N=12$). At $N=25$ in Exclusion, zero labeled or mislabeled runs converge within 30 rounds compared to 8/100 unlabeled runs.
- **Stylistic recognition and vote adoption dissociate cleanly**: The character-normalized stylistic log-probability gap remains small (at most 0.07 nats/char) and consistently tracks true model architecture even under mislabeling. By contrast, the vote-adoption log-probability gap is near zero when unlabeled, widens substantially when labeled, and flips to track the visible label under mislabeling; moreover, self-identification probes show models name their true family only 35% of the time without tags and repeat a false prompt label 78% of the time.

## Highlights & Insights
- **Clean counterfactual and neutral-color isolation**: By shuffling model-family labels on fixed architectures and repeating the design with arbitrary color tokens, the paper cleanly separates minimal-group categorical clustering from writing style, model capability, and brand reputation. This experimental template can be reused directly to audit other incidental agent metadata such as team IDs, deployment regions, or privilege tags.
- **Token-level mechanistic probing**: Pairing a character-normalized message likelihood probe with a context-conditioned fixed vote-continuation probe moves beyond behavioral correlations to show that models weakly detect architectural style yet act on the prompt-visible identity tag. This diagnostic pattern transfers naturally to studying authority bias and conformity in multi-agent systems.
- **Zero-cost architectural mitigation (agent-facing anonymization)**: Provider and model-family metadata needed for routing, calibration, debugging, and accountability should reside exclusively at the orchestrator layer, while agent-facing contexts expose only task-relevant capability descriptors—preserving model diversity without turning it into factional division.

## Limitations & Future Work
- **Scope of models and interaction topologies**: Evaluation covers five open-weight model families (plus Seed-OSS) in synchronous, text-only, fan-out-2 voting games; proprietary frontier models, strongly asymmetric model sizes, and richer agentic workflows involving tool use, code review, or hierarchical routing remain untested.
- **Single protocol for externally graded tasks**: Although GPQA-Diamond introduces objective correctness, it reuses the Leader Election consensus protocol to select the final answer, leaving open how strongly visible identity labels degrade accuracy under majority voting, structured debate, or specialized division-of-labor pipelines.
- **Future mitigation beyond anonymization**: In deployments where agent identities cannot be fully hidden (e.g., cross-organization provenance or explicit capability routing), investigating prompt-level debiasing, identity-scrubbing communication middleware, or post-training alignment to suppress unnecessary in-group coalitioning is a promising direction.

## Related Work & Insights
- **vs LLM-as-a-judge self-preference (Panickssery et al., 2024; Wataoka et al., 2025)**: Prior work focuses on single-model evaluators favoring their own outputs due to low-perplexity stylistic familiarity without explicit tags; this paper shows that in multi-agent interaction, stylistic preference is tiny compared to the large, disruptive factionalism induced by prompt-visible identity labels.
- **vs Anonymized multi-agent debate (Choi et al., 2026)**: Choi et al. address self-versus-peer response ownership bias within single-architecture or persona-based debates; this work preserves sender IDs and manipulates categorical model-family labels across heterogeneous architectures, showing that group tags alone reorganize the interaction graph into factions.
- **vs Minimal group paradigm and LLM social bias (Tajfel, 1970; Hu et al., 2025; Wang et al., 2026)**: Prior social-identity studies rely on human demographic categories or explicit us-versus-them framing; this paper demonstrates that routine engineering metadata (and even neutral color tokens) suffices to trigger minimal-group factionalism in no-stakes multi-agent cooperation with measurable compute and accuracy costs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to identify and causally isolate prompt-visible model identity as a trigger of spontaneous factionalism in heterogeneous multi-agent LLM systems.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans three tasks, multiple roster sizes and balances, counterfactual mislabeling, neutral colors, Gemma-free and shared-sampling controls, plus rigorous statistical and log-prob analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formalization, crisp experimental narrative, well-structured tables, and informative qualitative trajectory excerpts.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediately actionable, zero-cost design rule (agent-facing anonymization) with broad relevance to modern multi-provider agent orchestration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scaling Multi-Agent Intelligence with Substrate-Centric Coordination](scaling_multi-agent_intelligence_with_substrate-centric_coordination.md)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](../../NeurIPS2026/llm_agent/recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](../../NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](../../NeurIPS2026/llm_agent/colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems](../../NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems.md)

</div>

<!-- RELATED:END -->
