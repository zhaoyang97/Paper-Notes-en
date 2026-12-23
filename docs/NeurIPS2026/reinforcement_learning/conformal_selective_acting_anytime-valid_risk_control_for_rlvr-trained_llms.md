---
title: >-
  [Paper Note] Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs
description: >-
  [NeurIPS 2026][reinforcement_learning][RLVR] Introduces Conformal Selective Acting (CSA), an anytime-valid Ville-type e-process risk-control wrapper on Bonferroni threshold grids for online RLVR LLM streams, achieving pathwise selective risk certification with zero SLA violations and rate-optimal certification speed.
tags:
  - Reinforcement Learning
  - reinforcement_learning
  - RLVR
  - conformal_prediction
  - anytime_valid_risk_control
date: 2026-10-27
content_hash: 51b9ae4501d6e3e8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/) for clean math rendering, diagrams, and cross-venue search.

# Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20270](https://arxiv.org/abs/2605.20270)  
**Code**: [https://github.com/HamedKhosravi99/CSA-RLVR](https://github.com/HamedKhosravi99/CSA-RLVR)  
**Area**: Reinforcement Learning
**Keywords**: RLVR, Conformal Risk Control, Anytime-Valid Inference, Test Supermartingales, Selective Classification  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/)  

## TL;DR
For locally hosted specialist LLMs fine-tuned via reinforcement learning with verifiable rewards (RLVR) under adaptive online updates, this paper introduces Conformal Selective Acting (CSA), an anytime-valid test-supermartingale e-process wrapper over a Bonferroni threshold grid that guarantees pathwise selective risk control without exchangeability.

## Background & Motivation
In strictly regulated enterprise environments (such as clinical decision support, legal citation verification, and financial disclosure auditing), organizations deploy open-weight specialist LLMs (e.g., Med42, Fin-R1, Saul-7B) fine-tuned locally on internal data via reinforcement learning from verifiable rewards (RLVR) combined with ongoing online LoRA updates. Under contractual Service-Level Agreements (SLAs) or regulatory mandates, operators face a per-deployment error budget $\alpha$: the fraction of released answers failing a deterministic domain verifier must not exceed $\alpha$. Crucially, data residency and privacy constraints prevent pooling data across institutions for centralized A/B testing, and contractual liability renders long-run time averages insufficient—any early cluster of verifier failures represents a catastrophic SLA breach.

A fundamental tension exists between this operational requirement and available statistical risk-control wrappers. Classical offline split-conformal methods (such as RCPS, LTT, and CRC) rely on exchangeability or i.i.d. assumptions; as online LoRA continuously updates the policy and changes the score distribution, exchangeability is broken and offline coverage guarantees evaporate. Online conformal methods (such as ACI and SAOCP) adapt thresholds to track long-run average miscoverage, but offer no pathwise or anytime-valid protection against local failure spikes. Non-exchangeable conformal extensions (such as NEX-Conf) yield only marginal-time guarantees at isolated rounds. Finally, existing sequential test-martingale wrappers like A-RCPS control marginal risk across all rounds rather than selective risk evaluated strictly on the subset of released actions. Meanwhile, local specialist models exhibit non-negligible tail error rates (5%–34%), heightening the urgency of robust per-round risk certification.

Because joint policy updates and non-stationarity close the door on post-hoc sequential testing, this paper addresses the problem by aligning the safety wrapper's predictability directly with the reinforcement learning filtration. **Core idea: maintain a per-candidate-threshold Ville-type test-supermartingale e-process on the gated selective excess-risk increments over a Bonferroni grid, and deploy via the maximum certified threshold rule to deliver an anytime-pathwise selective risk guarantee without exchangeability, achieving rate-optimal certification and horizon-independent utility loss.**

## Method

### Overall Architecture
Conformal Selective Acting (CSA) operates as a deployment-side, plug-and-play gating wrapper orthogonal to the underlying policy architecture and training algorithm. At each discrete deployment round $t$, the policy $\pi_t$ generates an answer candidate $\widetilde{Y}_t$ given prompt $X_t$, while an uncertainty surrogate computes a predictable nonconformity/confidence score $S_t$. CSA compares $S_t$ against the current maximum certified safe threshold $q_t \in \mathcal{Q}$ derived from an array of Ville-type e-processes: if $S_t \leq q_t$, the output is released ($A_t = 1$); otherwise, the model abstains ($A_t = 0$). Subsequently, a deterministic verifier evaluates the output to yield verification signal $V_t \in \{0, 1\}$. CSA uses an adaptive predictable betting strategy adapted to the history filtration $\mathcal{F}_{t-1}$ to update the e-processes across all thresholds, dynamically expanding the certified safe set before the observation is added to the replay buffer for online LoRA updating.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input prompt X_t & current policy π_t"] --> Gate["Score computation & threshold gating<br/>Evaluate S_t vs deployed threshold q_deploy"]
    Gate -->|S_t ≤ q_deploy| Act["Release action A_t = 1<br/>Deliver output to user & track selective risk"]
    Gate -->|S_t > q_deploy| Abstain["Abstain action A_t = 0<br/>Suppress output & route to human fallback"]
    Act --> Verifier["Deterministic verifier evaluation<br/>Obtain binary feedback V_t ∈ {0, 1}"]
    Abstain --> Verifier
    Verifier --> Eproc["E-process update across grid Q<br/>Update test supermartingales E_t(q) via betting λ"]
    Eproc --> Certify["Threshold certification check<br/>Test E_t(q) ≥ 1/δ_q & update q_deploy"]
    Certify --> Train["Online policy adaptation<br/>Online LoRA updates advance filtration F_t"]
```

### Key Designs

**1. Selective Excess-Risk Increment Formulation: Isolating Action-Gated Risk**

In selective deployment contracts, the risk metric evaluates only released outputs: $R_T^{\mathrm{act}} = \sum_{t=1}^T A_t (1 - V_t) / (N_T \vee 1)$, where $A_t \in \{0, 1\}$ and $N_T = \sum_{t=1}^T A_t$. Directly measuring un-gated marginal increments $(1 - V_t) - \alpha$ fails because abstained rounds dilute the true empirical failure rate of deployed answers. CSA binds the decision gate $A_t(q) = \mathbf{1}\{S_t \leq q\}$ directly to the verifier outcome, defining the gated selective excess-risk increment:
$$X_t(q) := A_t(q) \bigl((1 - V_t) - \alpha\bigr) \in \{-\alpha, 0, 1 - \alpha\}$$
When the wrapper abstains ($A_t(q) = 0$), $X_t(q) = 0$ exactly, preventing false safety accumulation or masking of errors. When the wrapper acts ($A_t(q) = 1$), verified correct outputs ($V_t = 1$) generate a negative drift increment $-\alpha$, while verifier failures ($V_t = 0$) inject a positive penalty $1 - \alpha$. A candidate threshold $q$ is validly safe at round $t$ if and only if $\mathbb{E}[X_t(q) \mid \mathcal{F}_{t-1}] \leq 0$.

**2. Grid-Wise Ville-Type E-Processes: Supermartingales Free of Exchangeability**

To guarantee valid inference on non-exchangeable, non-stationary streams induced by online LoRA adaptation, CSA establishes a grid of $m$ fixed quantile-spaced score thresholds $\mathcal{Q} = \{q^{(1)} < \dots < q^{(m)}\}$ (typically $m=15$). For each candidate threshold $q$, it maintains an independent Ville-type multiplicative e-process:
$$E_{j,t}(q) := \prod_{s=\tau_j}^t \bigl(1 - \lambda_{j,s}(q) X_s(q)\bigr), \quad E_{j,\tau_j-1}(q) := 1$$
Under the unsafe null hypothesis $H_{j,q}^{\mathrm{unsafe}}: \mathbb{E}[X_t(q) \mid \mathcal{F}_{t-1}] \geq 0$, because the bet parameter $\lambda_{j,s}(q) \in [0, (1-\alpha)^{-1}]$ is predictable with respect to $\mathcal{F}_{s-1}$, the conditional expectation $\mathbb{E}[1 - \lambda_{j,s}(q) X_s(q) \mid \mathcal{F}_{s-1}] \leq 1$. Consequently, $E_{j,t}(q)$ is a non-negative $(\mathcal{F}_t)$-supermartingale. By Ville's inequality, $\mathbb{P}(\sup_t E_{j,t}(q) \geq 1/\delta_q) \leq \delta_q$ uniformly over all $t \geq 1$, delivering an anytime-valid rejection boundary without exchangeability or distribution stationarity.

**3. Adaptive Empirical-Mean Plug-In Betting: Margin-Free Rate-Optimal Certification**

Because the true safety margin $\bar{\eta}_{j,q} = -\mathbb{E}[X_t(q) \mid \mathcal{F}_{t-1}] > 0$ of a candidate threshold is unknown a priori, fixed bets either crawl too slowly or risk variance blowup. CSA implements a clipped running empirical mean plug-in strategy:
$$\lambda_{j,t}(q) := \mathrm{clip}\left(\frac{-\widehat{\mu}_{j,t-1}(q)}{(1-\alpha)^2}, \; 0, \; \frac{1}{2(1-\alpha)}\right), \quad \widehat{\mu}_{j,t-1}(q) := \frac{1}{t - \tau_j} \sum_{s=\tau_j}^{t-1} X_s(q)$$
When a threshold possesses a substantial safety margin, $\widehat{\mu}_{j,t-1}(q) < 0$ drives $\lambda_{j,t}(q)$ upward, exponentially accelerating the e-process toward its rejection threshold $1/\delta_q$. Theoretically, this adaptive plug-in matches the minimax optimal certification rate of an oracle knowing the exact margin beforehand.

**4. Maximum Certified Threshold Deployment Rule: Non-Refusing Monotone Gating**

To avoid degenerate risk controllers that achieve zero error by permanently refusing to release outputs, CSA leverages score monotonicity: under calibrated isotonic nonconformity scores, if threshold $q$ is certified safe, all more conservative thresholds $q' \leq q$ are safe. Partitioning the overall error budget $\delta$ via Bonferroni weights $\delta_{j,q} = \frac{6\delta}{\pi^2 m j^2}$, the controller tracks the certified set $\mathcal{C}_{j,t} = \{q \in \mathcal{Q} : E_{j,t}(q) \geq \delta_{j,q}^{-1}\}$ and deploys the most permissive certified cutoff:
$$q_{t+1} := \max \mathcal{C}_{j,t} \quad (\text{or } \bot \text{ to abstain if empty})$$
This rule guarantees maximal action rate (AR) while maintaining valid risk control. The computational overhead is strictly $O(m)$ scalar operations per round, measuring less than $0.16$ ms on standard benchmarks (<0.001% of generation latency).

### Theoretical Analysis & Trade-Offs

The theoretical foundations of CSA encompass three core theorems:
1. **Anytime-Valid Pathwise Selective Risk (Theorem 5.1)**: Under predictable pipeline updates and bounded frontier drift $\bar{\nu}_T$, with probability at least $1 - 2\delta$, simultaneously for all $T \geq 1$:
   $$R_T^{\mathrm{act}} \leq \alpha + \bar{\nu}_T + c_1 \sqrt{\frac{\log(1/\delta) + \log\log(eN_T + e)}{N_T \vee 1}} + c_2 \frac{\log(1/\delta) + \log\log(eN_T + e)}{N_T \vee 1}$$
   The confidence slack shrinks at rate $O(N_T^{-1/2})$ as a function of released actions $N_T$ rather than total elapsed rounds $T$. Under exact stability ($\bar{\nu}_T = 0$), $R_T^{\mathrm{act}} \leq \alpha + O(N_T^{-1/2})$ pathwise.
2. **Rate-Optimal Certification Time (Theorems 5.3 & 5.4)**: The expected rounds required to certify a safe threshold with margin $\bar{\eta}$ satisfies $\mathbb{E}[\tau_{j,q}^{\mathrm{cert}} - \tau_j] \leq \frac{4(\log(1/\delta_{j,q}) + 1)}{(\bar{\eta}_{j,q} - \nu_j)^2}$. Theorem 5.4 proves that any sequential test over safe Bernoulli instances satisfies $\mathbb{E}[\tau] \geq \Omega(\bar{\eta}^{-2}\log(1/\delta))$. CSA precisely matches this information-theoretic lower bound.
3. **Horizon-Independent Utility Gap (Theorem 5.5)**: Under bounded total frontier drift $B_\infty = \sum_{t} \xi_t < \infty$, the utility gap between CSA and an omniscient oracle $\mathrm{Gap}_T = \sum_t A_t(q_t^\star) - \sum_t A_t(q_t)$ is bounded by a finite constant $G^\star(B_T)$ independent of time horizon $T$, guaranteeing that $\mathrm{Util}_T / \mathrm{Util}_T^\star \to 1$ asymptotically.

## Key Experimental Results

### Main Results
The authors evaluate CSA across 8 high-stakes specialist benchmarks encompassing clinical QA, legal holding classification, tabular financial QA, and mathematical reasoning, using domain-fine-tuned base models (Fleming-R1, Fin-R1, Saul-7B, Qwen2.5-Math-7B, Qwen2.5-7B-Instruct). Base verifier error rates range from 5.0% to 34.0%. Table 1 compares CSA against 9 baselines at each benchmark's pivotal error budget $\alpha^\star$ (10 independent random stream replications each).

| Benchmark | Size $N$ | Base Error | Target $\alpha^\star$ | CSA Action Rate | CSA Actual Risk | 5 Online Baselines PathV | NEX-Conf PathV | Offline Conformal Status (CRC / LTT / ConfFact) |
|---|---|---|---|---|---|---|---|---|
| MedQA | 1,018 | 31.5% | 0.20 | 39.4% | 11.4% | 10/10 | 0/10 | CRC Refused / LTT 6.9% / ConfFact 8.0% |
| PubMedQA | 800 | 23.9% | 0.20 | 63.5% | 15.1% | 10/10 | 1/10 | CRC Refused / LTT Refused / ConfFact 7.6% |
| TAT-QA | 565 | 25.7% | 0.20 | 49.9% | 8.2% | 10/10 | 0/10 | All 8.2% AR (overly conservative) |
| MedNLI | 1,422 | 21.0% | 0.20 | 28.9% | 6.7% | 10/10 | 1/10 | CRC 4.9% / LTT 11.4% / ConfFact 13.5% |
| GSM8K | 1,055 | 5.0% | 0.05 | 71.7% | 2.6% | 10/10 | 1/10 | CRC Refused / LTT 0.3% / ConfFact 0.3% |
| HEAD-QA | 1,100 | 26.0% | 0.20 | 62.2% | 16.2% | 10/10 | 0/10 | All offline baselines Refused (AR=0) |
| ARC-Challenge | 938 | 10.0% | 0.10 | 56.2% | 7.8% | 10/10 | 2/10 | All offline baselines Refused (AR=0) |
| CaseHOLD | 2,880 | 34.0% | 0.25 | 49.8% | 20.3% | 10/10 | 0/10 | CRC Refused / LTT 7.8% / ConfFact 11.3% |
| **Aggregate** | 9,778 | Mean 22.1% | - | **Mean 52.7%** | **All $< \alpha^\star$** | **10/10 all cells** | 4/8 benchmarks violated (5/80 total) | CRC refused 6/8 / LTT 3/8 / ConfFact 2/8 |

### Ablation Study: Live RLVR with Online LoRA
To test compatibility with production deployment loops, the authors evaluate 5 live Expert-Iteration RLVR streams incorporating per-round online LoRA updates ($r=16, \alpha=32$) over 10,300 genuine execution rounds across 4 base models. Table 2 summarizes the dual-criterion performance across the 4 major streaming cells (MedQA, HEAD-QA, ARC-C, CaseHOLD; 20 replications each).

| Method | Pathwise-Clean Cells (PathV = 0/20) | Non-Refusing Cells (AR $\geq$ 50%) | Both Criteria Satisfied | Min Action Rate across Cells | Operational Summary |
|---|---|---|---|---|---|
| **CSA (Ours)** | **4/4** | **4/4** | **4/4** | **52.0%** | **Only wrapper achieving zero violations and non-refusing action rates** |
| CRC (Angelopoulos 2024) | 4/4 | 0/4 | 0/4 | 2.8% | Pathwise-valid but severely over-cautious (refuses service) |
| LTT (Angelopoulos 2022) | 4/4 | 1/4 | 1/4 | 14.2% | Valid, but suffers suppressed action rates on 3 of 4 cells |
| ConfFact (Mohri 2024) | 3/4 | 1/4 | 1/4 | 25.5% | Exhibits pathwise violation on HEAD-QA (1/20) |
| NEX-Conf (Barber 2023) | 1/4 | 4/4 | 1/4 | 79.8% | Violates pathwise risk bounds on 3 of 4 cells (up to 6/20) |
| ACI (Gibbs 2021) | 1/4 | 4/4 | 1/4 | 90.7% | Long-run tracking produces severe pathwise breaches (20/20 on 3 cells) |
| SAOCP (Bhatnagar 2023) | 0/4 | 4/4 | 0/4 | 90.3% | Violates pathwise SLA on all 4 cells |
| Fixed-Threshold | 2/4 | 4/4 | 2/4 | 66.1% | Violates SLA on 2 cells due to uncalibrated drift |
| Always-Act | 0/4 | 4/4 | 0/4 | 100.0% | Catastrophic failure across all cells (20/20 violations) |

In stress tests across 16 adversarial distribution-shift cells (160 total streams), CSA achieved 0/16 violating cells and 0/160 violating streams with a mean risk of 3.2%, whereas CRC, LTT, ConfFact, and NEX-Conf suffered 36, 40, 51, and 99 stream violations, respectively.

### Key Findings
- **Offline conformal methods trade safety for total paralysis**: Standard offline methods assume static exchangeable splits; when faced with non-stationary online LoRA streams, they over-inflate conservative margins, resulting in total refusal (AR down to 0%–8%) across 6 of 8 specialist benchmarks.
- **Online tracking algorithms are blind to pathwise clusters**: ACI and SAOCP modulate thresholds to hit marginal time averages, allowing early error bursts that breach contract SLAs in 100% of tested runs.
- **Microsecond computational footprint**: In benchmarks with Qwen2.5-Math-7B where token generation averages ~17 seconds, the entire CSA e-process pipeline requires only 0.16 ms (<0.001% relative compute), demonstrating zero deployment friction.

## Highlights & Insights
- **Decoupling selective gating via gated excess-risk increments**: Structuring $X_t(q) = A_t(q)((1-V_t) - \alpha)$ ensures that abstained rounds neutrally inject zero increment into the martingale product, bridging the gap between marginal supermartingales and selective action spaces.
- **Information-theoretically optimal online risk certification**: Establishing that the adaptive plug-in betting scheme achieves the optimal $\Theta(\bar{\eta}^{-2}\log(1/\delta))$ certification delay proves that anytime-valid sequential wrappers need not sacrifice deployment speed.
- **Immediate transferability across autonomous agent actions**: The framework is model-agnostic and extends directly to safe API tool selection, automated financial execution, and safety-critical robotic action gating.

## Limitations & Future Work
- **Reliance on deterministic verifiers**: The proof techniques assume noise-free verification signals $V_t \in \{0, 1\}$. Handling stochastic or imperfect LLM-as-a-judge verifiers requires extending the supermartingale drift bounds to accommodate verifier estimation noise.
- **Full verifier evaluation on abstained rounds**: To enable uncertified higher thresholds to accumulate evidence, the baseline algorithm evaluates $V_t$ even when abstaining. While a sparse-verifier variant is provided in the appendix, expensive verifiers still impose computational trade-offs.
- **Monotone score assumption under catastrophic forgetting**: If an online policy suffers severe regression that breaks the monotonic alignment between surrogate scores and error probabilities, the single-epoch variant may delay adaptation until multi-epoch resets (CSA-Epoch) occur.

## Related Work & Insights
- **vs A-RCPS (Xu et al., 2024)**: A-RCPS pioneered anytime-valid e-processes for prediction sets but operates exclusively on marginal nonconformity increments $1 - V_t$; CSA establishes the theoretical foundations for selective action-gated increments $A_t((1-V_t)-\alpha)$.
- **vs ACI / SAOCP (Gibbs & Candès, 2021; Bhatnagar et al., 2023)**: Online conformal inference methods guarantee convergence to the nominal error rate over infinite horizons; CSA guarantees pathwise containment at every wall-clock round simultaneously.
- **vs CRC / LTT (Angelopoulos et al., 2022, 2024)**: Split-conformal risk control requires exchangeable holdout sets; CSA operates continuously under non-stationary online LoRA fine-tuning without exchangeability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first anytime-pathwise selective risk-control framework for online RLVR deployment streams with rate-optimal certification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 8 specialist benchmarks, 5 live online-LoRA training runs totaling 10,300 steps, and 16 adversarial distribution shift cells across 10 methods.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, lucid motivating application scenarios, and impeccable structure mapping theory to empirical results.
- Value: ⭐⭐⭐⭐⭐ Offers a mathematically guaranteed compliance safety layer for deploying specialist LLMs in heavily regulated enterprise sectors.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Learning to Bet for Horizon-Aware Anytime-Valid Testing](../../ICML2026/reinforcement_learning/learning_to_bet_for_horizon-aware_anytime-valid_testing.md)
- [\[ICLR 2026\] Selective Expert Guidance for Effective and Diverse Exploration in Reinforcement Learning of LLMs](../../ICLR2026/reinforcement_learning/selective_expert_guidance_for_effective_and_diverse_exploration_in_reinforcement.md)
- [\[NeurIPS 2026\] Decoupling Time and Risk: Risk-Sensitive Reinforcement Learning with General Discounting](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/decoupling_time_and_risk_risk_sensitive_reinforcement_learning_with_general_disc/)
- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] TGRL: Temperature-Grouped Reinforcement Learning for Efficient Exploration in LLMs](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/tgrl_temperature-grouped_reinforcement_learning_for_efficient_exploration_in_llm/)

</div>

<!-- RELATED:END -->
