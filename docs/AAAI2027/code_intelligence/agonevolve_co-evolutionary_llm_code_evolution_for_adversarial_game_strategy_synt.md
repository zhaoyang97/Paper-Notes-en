---
title: >-
  [Paper Note] AgonEvolve: Co-Evolutionary LLM Code Evolution for Adversarial Game Strategy Synthesis
description: >-
  [AAAI 2027][Code Intelligence][Program Synthesis] AgonEvolve evolves executable game strategies against a changing opponent pool and leads the fixed-evaluator baselines on all 13 reported tasks at the task level.
tags:
  - AAAI 2027
  - Code Intelligence
  - Program Synthesis
  - Code Evolution
  - Co-evolution
date: 2026-12-09
content_hash: 557fe46b8bc11700
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/code_intelligence/agonevolve_co-evolutionary_llm_code_evolution_for_adversarial_game_strategy_synt/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/code_intelligence/agonevolve_co-evolutionary_llm_code_evolution_for_adversarial_game_strategy_synt/) for clean math rendering, diagrams, and cross-venue search.

# AgonEvolve: Co-Evolutionary LLM Code Evolution for Adversarial Game Strategy Synthesis

**Conference**: AAAI 2027 (acceptance self-reported in the preprint; not independently verified)  
**arXiv**: [2606.10389](https://arxiv.org/abs/2606.10389)  
**Area**: Code Intelligence  
**Keywords**: program synthesis, code evolution, co-evolution, game strategy  
**Web**: [https://en.papernotes.org/AAAI2027/code_intelligence/agonevolve_co-evolutionary_llm_code_evolution_for_adversarial_game_strategy_synt/](https://en.papernotes.org/AAAI2027/code_intelligence/agonevolve_co-evolutionary_llm_code_evolution_for_adversarial_game_strategy_synt/)  

## TL;DR

AgonEvolve uses a large language model (LLM) to evolve directly executable game strategies, then uses deep evaluation to select champions, update the opponent pool, and upweight the hardest opponent, achieving the highest task-level score on all 13 reported game tasks.

## Background & Motivation

FunSearch and OpenEvolve use an LLM as a program mutation operator: it sees existing code and execution feedback, then proposes a revision that the same evaluator can test. A fixed evaluator is natural for program search with a well-defined external objective, but in games it can grow stale. With two equally weighted opponents, for example, winning every game against a random player and losing every game against a Monte Carlo tree search player still earns 0.50. The strategy may learn to win more easy matches without addressing the harder ones.

Once several candidates consistently defeat the fixed pool, the problem shifts from favoring easy opponents to barely distinguishing candidates at all. Playing more games against the same opponents reduces measurement noise but cannot restore a score gap that has nearly vanished. Yet giving the highest fast-scoring candidate a place in the opponent pool carries a different risk: a single ranking error can change the fitness signal for many later iterations rather than just waste one mutation.

The goal is still to produce something code evolution is good at: a program that can be inspected, modified, and run on its own rather than a policy network that must be trained separately. **Core Idea**: let a re-tested champion change the opponent pool for future evaluations, then let that champion's hardest opponent guide the next stage of code evolution.

## Method

### Overall Architecture

The inputs are the game rules, action interface, seed strategy program, and weighted initial opponent pool. During search, the clustered population provides parent programs, and the LLM rewrites code using the rules and per-opponent feedback. Hierarchical Deep Evaluation uses inexpensive games for routine search and re-tests leaders at epoch boundaries; Epoch-Based Opponent Co-evolution and Weakness Pressure then update the next epoch's evaluator. Search returns an executable strategy program. At play time, it takes an observation and the legal actions and returns an action without calling the LLM or updating the opponent pool.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Rules, seed program<br/>and initial opponent pool"] --> B["Clustered Code Mutation"]
    B --> C["Hierarchical<br/>Deep Evaluation"]
    C -->|Routine fast-score feedback| B
    C -->|Epoch re-test winner| D["Epoch-Based<br/>Opponent Co-evolution"]
    D --> E["Weakness Pressure"]
    E -->|Updated pool and weights| B
    C -->|Selected at the end of search| F["Strategy program<br/>returns actions during play"]
```

### Key Designs

**1. Clustered Code Mutation: show each rewrite which matchups went badly**

The mutation described in §3.1 and Appendix H.1–H.3 is not a random edit to a few lines. The system clusters the population by aggregate score and per-opponent metrics, samples clusters via a softmax over elite scores, and selects a parent according to an exploration or exploitation rule. The prompt supplies the rules, parent, reference programs, and per-opponent results. Parents with the same overall score can lose to different opponents; that feedback tells the model where a rewrite might help without asking it to infer the cause from a single number.

The LLM rewrites the parent using the game rules and per-opponent feedback, returning complete, directly executable strategy code rather than a training update rule. A candidate reaches fitness evaluation only after a syntax check and a validation game. Generation and runtime failures are thus treated differently from legal but weak play. Keeping several programs in the archive also means that each rewrite need not start from the current highest scorer.

**2. Hierarchical Deep Evaluation: spend games where the decision changes later search**

Fitness is a candidate's weighted game score on the current pool: $F(s)=\sum_i w_i\operatorname{WR}(s,o_i)$. The $w_i$ are nonnegative and sum to 1; $\operatorname{WR}$ scores wins, draws, and losses as 1, 0.5, and 0, with seats balanced. Routine fast evaluation updates the population and helps select parents. At each epoch boundary, the top 3 by fast score are re-tested against the same current pool to select the champion. The fast tier therefore does not have to identify the exact winner.

In the preliminary comparison in §3.3, the Spearman correlation between 3-game fast scores and 20–40-game deep scores was only 0.11 ($p=0.69$). The deep budget reported in the main text ranges from 8–200 games per opponent depending on the task. Proposition 2 in §3.5 uses Hoeffding's inequality to explain the value of re-testing when game samples are independent and bounded: with 6 uniformly weighted opponents, a true gap of 0.1 and an allowed misranking probability of 0.1 give a sufficient bound of about 123 games per opponent. This is not an empirical threshold, nor does it guarantee that the true best candidate makes the fast top 3.

**3. Epoch-Based Opponent Co-evolution: turn the re-test winner into a new reference opponent**

The pool is updated every 30 iterations on OpenSpiel and every 50 on maritime capture the flag (MCTF). Under Algorithm 2 in Appendix H.4, if the pool is already at its configured capacity and the champion's win rate against any incumbent reaches the retirement threshold, the lowest-weight eligible opponent is removed. If none qualifies, retirement is not forced. The champion then joins with a starting weight of 0.20, followed by normalization of the whole pool. The retirement threshold is 0.90 on OpenSpiel and 0.95 on MCTF.

Keeping only the latest champion would discard previously tested styles, particularly when matchup outcomes are intransitive. Retaining other champions and third-party engines preserves several ways to test fresh programs. Proposition 1 in §3.5 gives an explanation only under a Bradley–Terry latent-strength model: if the candidate is ahead of the strongest fixed opponent by $\Delta$, the upper bound on fitness sensitivity to strength decays as $e^{-\Delta}$; a champion within 1 strength unit with weight $w_c$ gives a local derivative of at least $0.19w_c$. This is neither a guarantee for intransitive games nor a convergence result.

**4. Weakness Pressure: make it worthwhile to address the clearest blind spot**

After adding the champion, the method finds the retained incumbent against which the champion had the lowest deep-evaluation win rate, excluding the champion itself. It doubles that opponent's weight up to a cap of 0.50 and rescales the other weights by a common factor so that the sum remains 1. This update uses per-opponent results and does not require a global ranking of opponents by strength.

The same win-rate increase can now make a larger contribution to fitness in the hardest matchup. Weakness Pressure does not treat a single loss as evidence of a weakness; it changes how the next epoch measures candidates. Deep evaluation thus affects both which program enters the pool and which matchup the subsequent search emphasizes.

### A Worked Example

At the first OpenSpiel epoch boundary after iteration 30, the top three fast-scoring programs play additional games against the current pool. If the fast and deep evaluations choose different winners, the deep result takes precedence. While the pool is below capacity, the previous opponents remain and the champion joins them. The retained opponents can still test earlier capabilities, but the incumbent that was hardest for the champion now carries more weight than before reweighting. This illustrates the search procedure rather than reporting measurements from a particular run.

## Key Experimental Results

### Main Results

The main OpenSpiel experiments use 150 iterations with weighted win rate on a fixed pool. MCTF uses 400 iterations, and the table also includes the win rate against 5 held-out opponents. Its Combined Score is $\mathrm{CS}=0.7\mathrm{WR}+0.3\min(1,\mathrm{Margin}/5)$, where $\mathrm{WR}$ is the mean win rate against 10 opponents and $\mathrm{Margin}$ is the average per-game point differential after clipping negative per-opponent margins to 0. Each row uses the same backbone throughout and reports mean ± standard deviation over 3 runs (Tables 2 and 3).

| Task / backbone | Metric | AgonEvolve | OpenEvolve | ShinkaEvolve |
|---|---|---:|---:|---:|
| Othello / Gemini-2.5-Flash | Weighted win rate | 0.954 ± 0.028 | 0.438 ± 0.009 | 0.551 ± 0.145 |
| Breakthrough / DeepSeek-V4-Flash | Weighted win rate | 0.817 ± 0.012 | 0.699 ± 0.114 | 0.339 ± 0.004 |
| Dark Hex / DeepSeek-V4-Flash | Weighted win rate | 0.857 ± 0.006 | 0.848 ± 0.015 | 0.860 ± 0.016 |
| Backgammon / DeepSeek-V4-Flash | Weighted win rate | 0.439 ± 0.005 | 0.363 ± 0.007 | 0.359 ± 0.009 |
| MCTF / DeepSeek-V4-Flash | Combined Score | 0.526 ± 0.075 | 0.382 ± 0.046 | 0.437 ± 0.028 |
| MCTF / DeepSeek-V4-Flash | Held-out win rate | 0.617 ± 0.072 | 0.312 ± 0.041 | 0.342 ± 0.054 |

AgonEvolve leads on all 12 OpenSpiel tasks after averaging over the three backbones, but leads in only 33 of the 36 individual task–backbone combinations. Including the separate MCTF comparison, the paper reports task-level leads on all 13 tasks. The authors also report placing 1st in the hardware round and 3rd in the simulation round of the AAMAS 2026 MCTF competition. Those placements are distinct from the repeated-run results in the table.

### Ablation Study

Table 16 in Appendix C compares OpenSpiel ablations under the same fixed pool and candidate-selection protocol. The cross-task averages below are separated by backbone, and the last row gives one non-averaged result. The full configuration reuses the main-experiment runs; ablated variants are run from scratch, with 3 runs per cell.

| OpenSpiel scope | Full | No opponent co-evolution | No deep evaluation | No weakness pressure | All three removed |
|---|---:|---:|---:|---:|---:|
| Mean over 12 tasks / DeepSeek-V4-Flash | 0.802 | 0.740 | 0.741 | 0.741 | 0.754 |
| Mean over 12 tasks / Gemini-2.5-Flash | 0.801 | 0.741 | 0.763 | 0.753 | 0.774 |
| Breakthrough / DeepSeek-V4-Flash | 0.817 ± 0.012 | 0.550 ± 0.000 | 0.719 ± 0.147 | 0.489 ± 0.081 | 0.502 ± 0.170 |

In the MCTF ablation, removing opponent co-evolution reduces the held-out win rate from 0.53 ± 0.14 to 0.26 ± 0.02. This comes from §4.3 and Figure 2 (Gemini-2.5-Flash, 400 iterations), not from the OpenSpiel averages above. The authors caution that each variant has only 3 runs and that opponent-paired significance tests cannot be treated as independent run-level replicates.

### Key Findings

- On the 10 OpenSpiel tasks with stronger external engines available as held-out opponents, mean held-out win rates were 0.521, 0.555, and 0.525 for DeepSeek-V4-Flash, Gemini-2.5-Flash, and DeepSeek-V4-Pro, respectively. All three exceed both matched baselines, but the method leads on 7/10 individual tasks, not all of them.
- The mean across-backbone range on OpenSpiel was 0.056, versus 0.148 and 0.133 for the two baselines. The mean within-cell standard deviation was 0.025, versus 0.036 and 0.037. The reported tests did not establish significance for the stability observations, so lower spread is not a confirmed robustness gain.
- §4.1 matches deep- and final-evaluation budgets, but AgonEvolve plays about 1.5 times as many fast-evaluation games per run because its pool is larger. Final OpenSpiel representatives are chosen by re-evaluation on the common fixed pool because search-time scores are not directly comparable across epochs; AgonEvolve additionally includes its epoch champions in the candidate set.

## Highlights & Insights

- The opponent pool is part of program search, not just a scoreboard. Spending more games just before a pool update addresses where measurement errors have the most lasting consequences rather than assigning high precision to every candidate.
- Program synthesis receives per-opponent feedback, not just an average. Even when two variants have the same aggregate score, the next mutation prompt can identify different kinds of game matchups in which they struggle.
- The fixed pool enables direct comparison, while the held-out pool measures transfer. Dynamic within-epoch fitness is neither a final leaderboard nor a substitute for independent tests against unfamiliar game opponents.

## Limitations & Future Work

- On near-saturated OpenSpiel tasks, ablation gaps at 150 iterations can fall within seed noise. Unequal game budgets also make it hard to separate added computation from the changed opponent distribution. A control could equalize the total number of fast-evaluation games and retain external opponents for transfer testing.
- Appendix H.2 says that a pool update does not trigger re-scoring of incumbent programs with fast evaluation. Old and new scores reflect different distributions and can favor earlier programs. Re-scoring candidates near selection boundaries could help without refreshing the entire population.
- As Appendix G.5 notes, retaining historical opponents can mitigate cyclic dominance but does not solve it. An alternative is to select opponents from a full cross-play matrix rather than injecting a single champion and test whether the resulting strategies perform more evenly across opponents.

## Related Work & Insights

- **vs OpenEvolve / ShinkaEvolve**: All use LLMs to rewrite scorable programs. In the main comparison, both baselines also use periodic deep evaluation, but it only corrects scores and selection; it does not add a new program to the opponent pool.
- **vs PSRO**: Both add approximate responses to an existing policy set. This paper uses LLM mutations to discover executable code and manages its pool via re-testing and weakness reweighting rather than solving for a Nash mixture in an empirical meta-game.

## Rating

- Novelty: 4/5. Opponent co-evolution is not new, but the combination of a re-testing gate and weakness reweighting is well matched to LLM code search.
- Experimental Thoroughness: 4/5. Fixed pools, held-out pools, and ablations in two domains provide complementary evidence, though small samples and unequal fast-evaluation compute limit attribution.
- Writing Quality: 4/5. Pseudocode and theoretical explanations help, but readers must examine the protocol to distinguish static benchmarks from dynamic fitness.
- Value: 4/5. It offers an evaluation design that can be reused for executable game strategy synthesis, with conclusions limited to the games and opponents tested.
