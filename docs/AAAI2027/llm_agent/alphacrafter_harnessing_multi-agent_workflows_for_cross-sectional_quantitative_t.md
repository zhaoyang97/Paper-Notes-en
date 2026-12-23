---
title: >-
  [Paper Note] AlphaCrafter: Harnessing Multi-Agent Workflows for Cross-Sectional Quantitative Trading
description: >-
  [AAAI 2027][Self-Supervised Learning][Multi-Agent Workflows] AlphaCrafter uses programmable validation to govern factor discovery, screening, and portfolio construction, with comparisons on two equity indices.
tags:
  - AAAI 2027
  - Self-Supervised Learning
  - Multi-Agent Workflows
  - Cross-Sectional Factors
  - Paper Trading
content_hash: de4b822f946ca8c7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/alphacrafter_harnessing_multi-agent_workflows_for_cross-sectional_quantitative_t/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/alphacrafter_harnessing_multi-agent_workflows_for_cross-sectional_quantitative_t/) for clean math rendering, diagrams, and cross-venue search.

# AlphaCrafter: Harnessing Multi-Agent Workflows for Cross-Sectional Quantitative Trading

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2605.05580](https://arxiv.org/abs/2605.05580)  
**Code**: [https://github.com/NJU-LINK/AlphaCrafter](https://github.com/NJU-LINK/AlphaCrafter)  
**Area**: LLM Agent  
**Keywords**: multi-agent workflows, execution harness, cross-sectional factors, portfolios, broker paper trading  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/alphacrafter_harnessing_multi-agent_workflows_for_cross-sectional_quantitative_t/](https://en.papernotes.org/AAAI2027/llm_agent/alphacrafter_harnessing_multi-agent_workflows_for_cross-sectional_quantitative_t/)  

## TL;DR

AlphaCrafter uses three agent stages with programmable validation to maintain a factor library, select factors, and construct portfolios; in the authors' broker paper-trading experiments, Gemini 3.1 Pro on CSI 300 and Claude Opus 4.6 on S&P 500 obtain their respective highest Sharpe ratios in Table 2, but neither achieves the highest annualized return in its market.

## Background & Motivation

Cross-sectional quantitative trading is not about forecasting a stock's price in isolation. It asks which stocks in the same universe are likely to outperform their peers. A factor expression must apply across that universe and hold up in different periods. A factor that works during a broad rally can lose its edge when stocks begin to diverge. Sequence models such as LSTM can fit predictors from historical data, but that does not make them capable of proposing, rejecting, and refreshing factors on their own.

Large language models (LLMs) can propose candidate expressions and interpret market information such as news. A research suggestion, however, is not a decision ready for a trading tool. If screening and risk checks live only in prompts, changing the model or repeating a run may change not only the result but also which checks are actually performed. AlphaCrafter leaves room for market interpretation, factor ideation, and code generation while making admission criteria, candidate ranking, backtest budgets, and rejection conditions explicit.

**Core idea: let the language model make proposals and let a programmable execution harness decide, through explicit interfaces and checks, which factors, ensembles, and strategies can move forward.**

## Method

### Overall Architecture

The system takes an asset universe, historical features, current market information, and an existing factor library. The Miner Cluster applies each expression to each stock's own historical window, validates the resulting cross-sectional scores, and updates the library. The Screener diagnoses the market regime and assigns directions and weights to selected factors. The Trader turns the ensemble into a portfolio strategy and executes only candidates that pass backtest requirements. Shared Memory archives the factors used, strategies executed, and returns realized during the round. These records are feedback available to later runs, not signals for back-propagation into the LLM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Market data and factor library"] --> M["Miner Cluster"]
    M -->|Updated factor library| S["Screener"]
    I -->|Current market information| S
    S -->|Signed ensemble and regime| T["Trader"]
    T --> O["Strategy and realized return<br/>or no execution"]
    O --> P["Shared Memory"]
    P -.->|Feedback for later rounds| M
```

### Key Designs

**1. Miner Cluster: treat generated expressions as hypotheses to test**

The Miner proposes several factor expressions conditioned on the market regime, but the LLM does not decide which expressions enter the library. On each historical date the system scores each stock and checks cross-sectional correlations with 1-day and 5-day forward returns. The information coefficient (IC) uses Pearson correlation, whereas Rank IC uses Spearman rank correlation. Their corresponding ratios, ICIR and Rank ICIR, divide the mean daily correlation by its standard deviation, distinguishing occasionally strong correlation from more consistent correlation. A factor is not a trajectory forecast for one stock; it is a rule that can be used repeatedly to compare stocks.

Algorithm 1 also checks the share of days with positive Rank IC, the coverage of valid signals, and normalized changes in asset ranks between adjacent dates. The last measure describes factor rank turnover, not executed trading volume. Together these checks can reject factors that only score a small subset of assets or cause frequent rank jumps. A candidate must clear the requirements for both horizons; exploration ends when all candidates in the round have been checked. Existing factors are rechecked at the 90-unit revalidation interval and removed on failure. Admission therefore means satisfying the current historical tests, not permanent certification.

**2. Screener: use recent evidence to set factor direction**

The Miner checks whether a factor has historical predictive strength; the Screener checks whether it suits the current regime. It calls a data tool before asking the LLM to assess trend, volatility, and correlation structure, and then filters factors on semantic relevance. For those that pass, Algorithm 2 averages daily Rank IC over a recent window whose forward returns are already observed. The absolute mean determines ranking and must reach $0.02$; the sign is preserved for the ensemble rather than dropping negatively correlated candidates.

The Screener ranks factors by the absolute value of mean recent Rank IC, then uses the LLM to judge whether a candidate is semantically redundant with an already selected factor. A similarity of $0.8$ or more to any selected factor blocks admission. The Screener normalizes the absolute scores into weights and retains their original signs. A recent sign reversal can therefore coexist with the historical admission criterion. A negative sign reverses a factor's contribution to composite ranking; it does not issue a short order for each stock. Semantic filtering judges expressions, but does not guarantee low correlations between realized factor values or exposures.

**3. Trader: search within a reference strategy and retain the option not to execute**

The Trader does not start from a blank strategy. The reference top-K strategy scores each asset by summing factor values multiplied by their directions and weights. The top and bottom of that ranking identify candidate long and short positions, subject to the applicable market settings. The parameter space also includes gross exposure and net exposure bias. The reference algorithm in Appendix A allocates equally within each side and adjusts current holdings to their targets. This interface separates factor expressions from order calculation.

Algorithm 3 samples parameters conditioned on the diagnosed regime, has the LLM generate code from the reference strategy, and uses a backtest tool to compute returns, the Sharpe ratio, and maximum drawdown. It backtests at most 3 candidates and picks the highest Sharpe ratio among candidates that pass all three thresholds. If none pass, it returns no strategy and 0, rather than automatically executing the least unfavorable option. The main text supports sampling exposure parameters, while Appendix B.3 separately lists fixed exposure settings for the market simulators. The reference settings, search space, and realized parameters in a particular round are not interchangeable.

**4. Shared Memory: separate the current prompt from the trajectory across rounds**

The paper distinguishes in-context memory available to the current call from persistent memory accessible to the agents. The first carries immediate market and task information; the second records selected factors, executed strategies, and subsequent performance so that later agents can access feedback or conditional directives. This separation avoids forcing all roles into one context while keeping records that can be revisited. The main text does not establish an independent benefit from memory, and Table 3 does not remove this component on its own.

### A Worked Example

This example illustrates the algorithm, not a reported return. Suppose three admitted and regime-relevant factors have mean recent Rank IC values of $0.04$, $-0.03$, and $0.01$. The first two stay if they pass semantic filtering and contribute in positive and negative directions, respectively. The third falls below $0.02$ and is excluded. The retained factors receive absolute weights in a $4:3$ ratio to produce each stock's composite score. The Trader receives this ensemble and the market diagnosis rather than the original natural-language suggestions. If none of its at most 3 candidates pass the backtest checks, the round produces no executable strategy.

## Key Experimental Results

### Main Results

Table 1 assigns 2016–2022 to training and 2023 to validation. Backtesting runs from 2024-01-02 to 2026-02-27, and broker API paper trading from 2026-03-02 to 2026-06-12. The latter covers only 69 trading days for CSI 300 and 73 for S&P 500. The authors use daily rebalancing and anonymized stock identifiers. Each LLM configuration runs 10 times, and the main table averages trials within the interquartile range under the authors' reporting protocol. Paper trading follows real market conditions but does not record real-money fills.

The following rows are selected from Table 2. Each cell reports annualized return (AR, %), Sharpe ratio (SR), and maximum drawdown (MDD, %), in that order. Drawdown is negative, so closer to zero is better. AR expresses compound return on an annual basis, while SR scales excess returns by volatility.

| Method | CSI 300 backtest | S&P 500 backtest | CSI 300 paper trading | S&P 500 paper trading |
|---|---:|---:|---:|---:|
| MACD | 21.77 / 0.9856 / -18.63 | 7.92 / 0.7203 / -19.88 | 10.29 / 0.8662 / -16.18 | 18.76 / 1.2209 / -19.47 |
| LSTM | 20.11 / 1.4279 / -12.21 | 16.26 / 1.3802 / -10.46 | 3.22 / 0.3469 / -11.59 | 7.52 / 0.8262 / -10.91 |
| AlphaAgent (Claude Opus 4.6) | 19.22 / 1.6648 / -8.92 | 14.51 / 1.2664 / -9.17 | 11.22 / 1.1783 / -9.92 | 15.75 / 1.5767 / -9.76 |
| AlphaCrafter (GPT 5.3 Codex) | 16.76 / 1.5268 / -8.98 | 13.51 / 1.2531 / -8.85 | 9.57 / 1.1275 / -9.07 | 14.02 / 1.4546 / -9.06 |
| AlphaCrafter (Claude Opus 4.6) | 18.88 / 1.6732 / -8.48 | 15.66 / 1.3425 / -7.98 | 10.70 / 1.1902 / -8.21 | 16.26 / 1.6012 / -9.53 |
| AlphaCrafter (Gemini 3.1 Pro) | 17.22 / 1.4852 / -9.27 | 14.52 / 1.3126 / -8.65 | 9.91 / 1.2001 / -8.17 | 14.25 / 1.4008 / -8.89 |

### Ablation Study

Table 3 uses Claude Opus 4.6 and compares backtests only. The table below reports AR (%), SR, and cross-trial AR standard deviation (percentage points). The variants both replace individual roles and test a change of interface while keeping the roles fixed.

| Config | CSI 300 AR / SR / AR standard deviation | S&P 500 AR / SR / AR standard deviation |
|---|---:|---:|
| Full model | 18.88 / 1.6732 / 3.03 | 15.66 / 1.3425 / 2.91 |
| Without Miner Cluster: static Alpha158 | 16.64 / 1.3515 / 3.53 | 14.02 / 1.1401 / 3.28 |
| Without Screener: all factors equally weighted | 15.87 / 1.3858 / 3.96 | 13.73 / 1.1377 / 4.12 |
| Without Trader: fixed reference strategy | 16.11 / 1.3284 / 4.15 | 13.32 / 1.1250 / 3.75 |
| Without programmable harness: natural-language coordination | 15.32 / 1.3628 / 4.02 | 14.53 / 1.2769 / 3.31 |
| Single agent: workflow run in one context | 14.83 / 1.1527 / 4.57 | 9.95 / 0.8631 / 4.16 |

### Key Findings

- With Claude Opus 4.6, the paper-trading Sharpe ratios are 1.1902 on CSI 300 and 1.6012 on S&P 500. Annualized return trails AlphaAgent with the same backbone in the former and MACD in the latter. In the S&P 500 backtest, LSTM's Sharpe ratio of 1.3802 also exceeds this version's 1.3425. The paper-trading advantage does not hold under every comparison.
- In the S&P 500 backtest, preserving the roles but switching to natural-language coordination lowers the Sharpe ratio from 1.3425 to 1.2769 and increases the cross-trial standard deviation of annualized return from 2.91 to 3.31 percentage points. The single agent performs worse still, but that change alters both role division and context organization, so it cannot identify either mechanism in isolation.
- The intervals in Figure 2 are the minima and maxima of 10 repeated S&P 500 backtests, not an estimate of market tail risk. In Figure 4, AlphaAgent and AlphaCrafter both sustain IC around 0.02 over four semiannual periods. The Alpha158 top20 variant that reselects factors within each period illustrates the relevance of updating, but does not establish forward tradability.

## Highlights & Insights

- The most informative comparison preserves the agent roles and replaces programmatic interfaces with natural-language coordination. It directly tests whether proposing and admitting candidates should be handled separately, rather than just comparing agent counts.
- Appendix C.1 checks expression novelty through operator-tree edit distance. Internal diversity averages within-library pairwise distances, and external novelty averages the distance from each generated factor to its nearest neighbor in Alpha158. GPT 5.3 Codex yields more structurally novel factors, but not necessarily stronger risk-adjusted performance. Expression novelty and out-of-sample utility are separate tests.
- Keeping an abstention branch and recording rejections can transfer to other domains. For instance, automated experiment scheduling can let a model propose conditions while a separate, inspectable validator checks budgets and constraints, stopping explicitly if no proposal qualifies.

## Limitations & Future Work

- The authors note that daily backtests and abstract cost models may miss market impact, variable spreads, and sudden liquidity declines. Two indices and three commercial backbones do not establish generalization to other assets, execution environments, or smaller models.
- Anonymizing stock identifiers cannot rule out memorized macroeconomic patterns. The authors say that paper trading occurred after the data cutoffs of all backbones; this is not independent verification that leakage was absent. Stronger replication would disclose model versions and timestamps, point-in-time data, constituent histories, and all trials rather than only a summary of the middle portion.
- Appendix C.3 finds a negative association between 10-day market range and net exposure in one representative S&P 500 trial ($r=-0.379$, $p=0.0056$). It is not causal evidence and does not replace tests of gross exposure or extreme scenarios. The paper's evidence is not investment advice.

## Related Work & Insights

- **vs AlphaAgent**: Both use LLMs for factor discovery, but AlphaAgent uses regularized search to address alpha decay. AlphaCrafter emphasizes role-specific validation, revalidation over time, and ensemble screening, making it a test of control across the pipeline.
- **vs TradingAgents / TradingGroup**: These methods aggregate information through role-based discussion. AlphaCrafter makes diagnosis, ensemble inputs, and strategy acceptance structured outputs. Discussion itself cannot substitute for execution checks.

## Rating

- Novelty: 4/5. The contribution is in verification interfaces across roles, not in the individual factor statistics or portfolio rank rules.
- Experimental Thoroughness: 4/5. Two markets, three backbones, and several ablations are covered, but the paper-trading window is short.
- Writing Quality: 4/5. The pseudocode is traceable, but the relationship between reference exposure, searched parameters, and realized settings needs a clearer account.
- Value: 4/5. The controlled comparisons inform auditable agent workflows but cannot establish real-world investment returns.
