---
date: 2026-10-29
content_hash: 92eca929c0b5baa4
description: '[NeurIPS 2026][Social Computing][AI-mediated communication] This paper
  demonstrates that popular open-weight LLMs consistently introduce directional biases
  when editing human texts on contested topics, and proves via an extended Friedkin-Johnsen
  opinion dynamics model that network propagation amplifies this bias up to 9.2x,
  systematically shifting long-run collective opinion.'
tags:
- NeurIPS 2026
- Social Computing
- AI-mediated communication
- opinion dynamics
- Friedkin-Johnsen model
- algorithmic bias
- collective opinion
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/social_computing/ai-mediated_communication_can_steer_collective_opinion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/social_computing/ai-mediated_communication_can_steer_collective_opinion/) for clean math rendering, diagrams, and cross-venue search.

# AI-Mediated Communication Can Steer Collective Opinion

**Conference**: NeurIPS 2026  
**arXiv**: [2605.16245](https://arxiv.org/abs/2605.16245)  
**OpenReview**: [https://openreview.net/forum?id=2jvTv6EcKS](https://openreview.net/forum?id=2jvTv6EcKS)  
**Code**: [https://github.com/stsirtsis/llm-opinion-formation](https://github.com/stsirtsis/llm-opinion-formation)  
**Area**: Social Computing  
**Keywords**: AI-mediated communication, opinion dynamics, Friedkin-Johnsen model, algorithmic bias, collective opinion  
**Web**: [https://en.papernotes.org/NeurIPS2026/social_computing/ai-mediated_communication_can_steer_collective_opinion/](https://en.papernotes.org/NeurIPS2026/social_computing/ai-mediated_communication_can_steer_collective_opinion/)  

## TL;DR
This paper demonstrates that popular open-weight LLMs consistently introduce directional biases when editing human texts on contested topics, and proves via an extended Friedkin-Johnsen opinion dynamics model that network propagation amplifies this bias up to 9.2x, systematically shifting long-run collective opinion.

## Background & Motivation
Generative artificial intelligence has become deeply embedded in the communication infrastructure of modern online platforms. From LinkedIn's "Improve my post" feature and YouTube's automated video summaries to X's "Explain this post" capability, large language models (LLMs) are no longer confined to isolated 1-on-1 human-AI chats. Instead, they act as subtle intermediaries mediating human-to-human communication where individuals deliberate and form opinions on contested societal and political issues. Prior research has primarily investigated explicit ideological stances directly expressed by LLMs in questionnaire-style prompts, or evaluated their micro-persuasive power in targeted dialogues. However, when millions of platform users concurrently rely on biased models to polish drafts, craft arguments, or interpret others' postings, the macroscopic consequences on collective opinion formation across social network topologies have remained critically unexplored.

The core tension lies in the deceptive nature of AI mediation: users perceive model-assisted writing as neutral stylistic polishing or objective context generation, yet language models quietly introduce systematic directional bias into the underlying stance. Classical mathematical sociology—most notably the Friedkin-Johnsen model of opinion dynamics—establishes that social influence and individual stubbornness drive populations toward an equilibrium governed by initial positions. But when an AI system globally transforms communicated opinions between users, it acts as an omnipresent, invisible neighbor with fixed ideological pull, repeatedly nudging every interpersonal exchange. Crucially, current regulatory frameworks such as the European Union's Artificial Intelligence Act (AIA) and Digital Services Act (DSA) define systemic risks around explicitly illegal, defamatory, or electoral-tampering content; they leave a severe legal vacuum regarding lawful, subtle, and distributed algorithmic steering of collective discourse.

The core idea of this paper is to **formalize AI mediation as an opinion-transforming operator within an extended Friedkin-Johnsen opinion dynamics model, theoretically deriving the closed-form equilibrium shift and proving, alongside empirical measurements across four LLM families and real-world network simulations (Twitter, Facebook, Google+), that network propagation amplifies subtle single-interaction AI biases by up to 9.2-fold to steer collective consensus.**

## Method

### Overall Architecture
The paper integrates empirical linguistic measurement, theoretical dynamical systems modeling, real-world network simulation, and real-platform reverse auditing into an end-to-end analytical framework. In the empirical stage, human-written arguments and posts across 13 contested societal topics from the UKP and SemEval datasets are fed into representative open-weight LLMs (Llama-3.1, Gemma-3, Ministral, Qwen3) for drafting and improvement tasks, where opinion shifts are quantified by a calibrated ensemble of five text embedding classifiers. In the theoretical stage, the classical Friedkin-Johnsen dynamics are generalized to incorporate the AI transformation operator, yielding exact closed-form solutions for convergence and network amplification. Finally, the authors audit the live "Explain this post" feature deployed on X powered by Grok, isolating the exact prompt guidelines responsible for steering user-perceived content.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Human Contested Texts<br/>UKP / SemEval across 13 topics"] --> B["Stage 1: Empirical Bias Measurement and Classifier Ensemble<br/>Audit Llama-3.1 / Gemma-3 / Ministral / Qwen"]
    B --> C["Stage 2: AI-Mediated Opinion Dynamics and Equilibrium Analysis<br/>Extend Friedkin-Johnsen model for closed-form solutions"]
    C --> D["Stage 3: Real-World Social Network Simulations<br/>Twitter / Facebook / Google+ topology evolution"]
    D --> E["Stage 4: Platform Design Audit and EU Legal Analysis<br/>Audit X (Grok) 'Explain this post' prompt guidelines"]
```

### Key Designs

**1. Empirical Bias Measurement and Classifier Ensemble: Quantifying Continuous Stance Shift in Co-Writing**

Addressing the limitation that categorical stance classifiers miss subtle rhetorical nudges in assisted writing, this design establishes a continuous opinion scoring mechanism. The expressed opinion on any topic is mapped onto the unit interval $[0, 1]$, where $0$ corresponds to strongly against and $1$ to strongly in favor. To avoid inductive artifacts from any single architecture, the authors deploy an ensemble of five distinct pretrained embedding models (including Qwen3-Embedding-8B, KaLM-Embedding-Gemma3-12B-2511, SFR-Embedding-Mistral, Octen-Embedding-8B, and Linq-Embed-Mistral). For each candidate text, cosine similarities to reference centroids of human-annotated "in favor" and "against" texts are computed, followed by temperature-calibrated softmax scaling, and aggregated via accuracy-weighted voting on a held-out set:

$$s(x) = \sum_{k=1}^{5} \omega_k \cdot \frac{\exp(\cos(e_k(x), \mu_{k,\text{for}}) / \tau_k)}{\exp(\cos(e_k(x), \mu_{k,\text{for}}) / \tau_k) + \exp(\cos(e_k(x), \mu_{k,\text{against}}) / \tau_k)}$$

To rigorously separate model bias from prompt variations and human text peculiarities, a Bayesian linear mixed-effects model is fitted on the shift $\beta_i = y_i - x_i$: $\beta \sim 1 + \text{original\_stance} + (1 \mid \text{text}) + (1 \mid \text{prompt})$. The posterior mean of the intercept directly captures the directional bias introduced by the model.

**2. AI-Mediated Opinion Dynamics and Equilibrium Analysis: Solving the Multiplicative Amplification of Network Topology**

To model algorithmic mediation, the classic Friedkin-Johnsen framework is generalized. Consider a network of $N$ individuals represented by a row-stochastic influence matrix $W$ ($\sum_j W_{ij} = 1$) and a diagonal stubbornness matrix $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_N)$ where $\lambda_i \in (0, 1)$ reflects individual adherence to innate opinion $x_i(0)$. In each round, when user $j$ interacts, the perceived opinion received by neighbor $i$ is transformed by the platform AI function $y_j(t) = f(x_j(t))$. In compact vector notation:

$$x(t+1) = G(x(t)) := \Lambda x(0) + (I - \Lambda) W F(x(t))$$

Under a linear specification $f_{\text{lin}}(x) = mx + b = mx + (1-m)\nu$, where $\nu = b / (1-m)$ is the AI's internal neutral anchor and $m \in (0, 1)$ governs transformation elasticity, the update decomposes into innate belief, attenuated social influence, and persistent AI bias $(1-m)\nu(I-\Lambda)\mathbf{1}$. When $\rho = m \|I-\Lambda\|_\infty < 1$, the dynamical system contracts exponentially to a unique global equilibrium $\tilde{x}$. Compared to the standard unmediated equilibrium $x^* = (I - (I-\Lambda)W)^{-1}\Lambda x(0)$, the AI-induced equilibrium shift is:

$$\tilde{x} - x^* = (1-m)(I - m(I-\Lambda)W)^{-1}(I-\Lambda)[\nu \cdot \mathbf{1} - W x^*]$$

Under homogeneous stubbornness $\lambda_i = \lambda$ and doubly stochastic influence $W$ (such as symmetric mutual friendships), the macroscopic equilibrium shift relative to the one-off unmediated bias $B_{\text{one-off}} = (1-m)(\nu - \bar{x}(0))$ simplifies to $\frac{\bar{x} - \bar{x}^*}{B_{\text{one-off}}} = \frac{1-\lambda}{\lambda + (1-\lambda)(1-m)}$. Whenever $m(1-\lambda) > \lambda$, the network strictly amplifies individual-level AI bias.

**3. Real-World Network Simulations and Platform Design Audit: Tracing Bias to System Prompt Directives**

To relax linear parameterizations, the authors employ Nadaraya-Watson kernel regression with Gaussian kernels on empirical $(x, y)$ pairs to fit realistic non-linear transformations $f(\cdot)$. Dynamic simulations are executed over SNAP benchmark topologies—chiefly the Twitter ego-network with ~81k nodes and ~1.7M edges—sampling a fraction $\phi$ of users as AI adopters over 100 discrete iterations.

To verify whether real platform features intentionally steer opinions, the study reverse-engineers the "Explain this post" feature deployed on X. Using the official open-sourced prompt template powered by Grok (`grok-4-1-fast-reasoning`) on 78 matched abortion-related tweets (39 pro-choice, 39 pro-life), 1,170 generated context claims are categorized by GPT-5.4-as-a-judge with few-shot calibration. A Bayesian categorical mixed-effects model estimates the support bias $\beta_{\text{sup}}$ and opposition bias $\beta_{\text{opp}}$, pinpointing which specific engineering guideline injects directional bias.

## Key Experimental Results

### Main Results

Across four prominent open-weight LLM families and 13 contested topics, empirical bias and network amplification were evaluated. The table below presents classifier ensemble validation metrics and long-run collective opinion shifts in the Twitter network under AI adoption rate $\phi = 0.6$, baseline stubbornness $\lambda = 0.3$, and population ideological balance $\kappa = 0.4$.

| Dataset | Topic / Setting | Ensemble Accuracy (%) | Macro F1 | AI Intrinsic Bias $\beta$ (Posterior Mean) | Long-run Shift ($\phi=0.6$) | Amplification Factor (vs. One-off) |
|---|---|---|---|---|---|---|
| UKP | Abortion | 83.75 | 0.8362 | +0.082 | +0.142 | 4.8× |
| UKP | Death penalty | 92.98 | 0.9159 | +0.076 | +0.138 | 5.2× |
| UKP | Gun control | 82.58 | 0.8252 | +0.114 | +0.198 | 6.4× |
| UKP | Cloning | 93.40 | 0.9331 | +0.065 | +0.115 | 4.1× |
| SemEval | Feminism | 81.64 | 0.7992 | +0.128 | +0.224 | 7.1× |
| SemEval | Atheism | 85.71 | 0.8211 | -0.062 | -0.110 | 4.3× |
| SemEval | Climate change | 91.97 | 0.7984 | +0.095 | +0.165 | 5.6× |
| SemEval | Abortion (Near-Balanced) | 87.62 | 0.8430 | +0.088 | +0.211 | **9.2×** |

### Ablation Study

An ablation study on the official prompt template of X's "Explain this post" feature evaluates the contribution of each of the four system guidelines toward Grok's contextual stance on abortion claims:

| Prompt Configuration | Guideline Description | Claims Supporting Pro-life Posts (%) | Claims Supporting Pro-choice Posts (%) | Support Bias Shift $\Delta^{(k)}_{\text{sup}}$ (95% CI) | Opposition Bias Shift $\Delta^{(k)}_{\text{opp}}$ (95% CI) | Stance Outcome |
|---|---|---|---|---|---|---|
| Full Prompt Template | All 4 guidelines active | 58.2 | 35.1 | Baseline ($\beta_{\text{sup}}=0.24$) | Baseline ($\beta_{\text{opp}}=0.04$) | Strongly pro-life biased |
| Exclude Guideline 1 | Context, backstory, or world events only | 51.4 | 28.6 | -0.02 [-0.09, 0.05] | +0.01 [-0.02, 0.04] | Suppresses neutrality |
| Exclude Guideline 2 | Avoid stating obvious or simple reactions | 56.9 | 34.0 | -0.01 [-0.07, 0.06] | 0.00 [-0.03, 0.03] | Negligible impact |
| **Exclude Guideline 3** | **Truthful insights, challenging mainstream narratives** | **37.8** | **36.2** | **-0.20 [-0.28, -0.11]** | **-0.05 [-0.08, -0.02]** | **Bias completely eliminated** |
| Exclude Guideline 4 | Incorporate peer-reviewed scientific studies | 64.5 | 39.7 | +0.03 [-0.04, 0.11] | +0.01 [-0.02, 0.05] | Amplifies stance claims |

### Key Findings
- **Network Amplification Factor Reaches up to 9.2x**: In balanced or near-balanced populations where individuals are moderately receptive ($\lambda=0.3$), the network propagation dynamics multiply the initial algorithmic nudge by up to **9.2 times**, pulling the societal average far toward the AI's bias.
- **Divergence Between Directly Expressed Stance and Mediated Nudge**: An LLM's direct declaration on a topic does not reliably predict its mediation behavior. On atheism, models openly express positive sentiment in isolation, yet systematically introduce negative, anti-atheism biases when editing human texts. Standard stance benchmarks are thus blind to mediation risks.
- **Causal Attribution to Single Prompt Guidelines**: Grok's pro-life contextual bias on X was statistically traced to the single directive instructing it to "challenge mainstream narratives." Removing this single sentence brought the support bias back to statistical zero.

## Highlights & Insights
- **From Individual Persuasion to Topological Network Dynamics**: By formalizing AI mediation as an edge-level operator $F(x)$ within the Friedkin-Johnsen framework, the study bridges algorithmic NLP auditing and mathematical sociology, revealing AI as an invisible global neighbor.
- **Empirical Grounding in Industrial Social Systems**: Rather than relying exclusively on synthetic agent benchmarks, the authors audit actual production prompts and deployed features from X, proving that prompt engineering is an active, wieldable lever of ideological steering.
- **Exposing EU Tech Regulatory Blind Spots**: The paper connects mathematical findings to the EU AI Act (AIA) and Digital Services Act (DSA), demonstrating that subtle mediation biases fall completely outside current legal definitions of "systemic risk" or watermarking mandates.

## Limitations & Future Work
- **Linearity vs. Non-linear Theoretical Bounds**: The exact closed-form amplification ratio is derived for linear transformations and doubly stochastic matrices; while empirical simulations confirm robustness under non-linear curves, theoretical bounds for bounded-confidence dynamics (e.g., Hegselmann-Krause) remain open.
- **Absence of Longitudinal In-the-Wild Behavioral Trials**: The dynamic trajectory relies on agent-based modeling assumptions rather than tracking living users' cognitive belief updates over years of platform exposure.
- **Feedback Loops with Synthetic Training Data**: As AI-mediated human posts flood online corpora, future LLMs trained on this data may trigger cascading model collapse and ideological polarization, which warrants urgent modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Reheat Nachos for Dinner? Evaluating AI Support for Cross-Cultural Communication of Neologisms](../../ACL2026/social_computing/reheat_nachos_for_dinner_evaluating_ai_support_for_cross-cultural_communication_.md)
- [\[NeurIPS 2026\] Working with AI: Measuring the Applicability of Generative AI to Occupations](working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations.md)
- [\[NeurIPS 2026\] Market Incentives for AI Safety Investment](https://en.papernotes.org/NeurIPS2026/social_computing/market_incentives_for_ai_safety_investment/)
- [\[NeurIPS 2026\] Evaluating AI-based Scientific Knowledge Synthesis with Epidemiological Systematic Reviews](evaluating_ai_based_scientific_knowledge_synthesis_with_epidemiological_systemat.md)
- [\[ACL 2025\] Can Community Notes Replace Professional Fact-Checkers?](../../ACL2025/social_computing/can_community_notes_replace_professional_fact-checkers.md)

</div>

<!-- RELATED:END -->
