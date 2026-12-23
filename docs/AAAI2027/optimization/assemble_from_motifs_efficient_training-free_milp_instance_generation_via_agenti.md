---
title: >-
  [Paper Note] Assemble from Motifs: Efficient Training-Free MILP Instance Generation via Agentic Refinement
description: >-
  [AAAI 2027][Optimization & Theory][MILP] MIGAR uses diagnostic feedback to refine typed MILP generators without training a class-specific generation model.
tags:
  - AAAI 2027
  - Optimization & Theory
  - Mixed-integer linear programming
  - Targeted instance generation
  - Agentic refinement
content_hash: a991b23a89dc46b4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/assemble_from_motifs_efficient_training-free_milp_instance_generation_via_agenti/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/assemble_from_motifs_efficient_training-free_milp_instance_generation_via_agenti/) for clean math rendering, diagrams, and cross-venue search.

# Assemble from Motifs: Efficient Training-Free MILP Instance Generation via Agentic Refinement

**Conference**: AAAI 2027 (acceptance as stated by the authors)  
**arXiv**: [2612.10684](https://arxiv.org/abs/2612.10684)  
**Code**: [https://github.com/thuiar/MIGAR](https://github.com/thuiar/MIGAR)  
**Area**: Optimization  
**Keywords**: mixed-integer linear programming, targeted instance generation, typed generators, agentic refinement  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/assemble_from_motifs_efficient_training-free_milp_instance_generation_via_agenti/](https://en.papernotes.org/AAAI2027/optimization/assemble_from_motifs_efficient_training-free_milp_instance_generation_via_agenti/)  

## TL;DR

MIGAR represents a mixed-integer linear programming (MILP) instance generator as an executable typed graph and has a coding agent revise it using discrepancy reports, placing first or tied first on five of six similarity measures across three standard problem classes without training a class-specific generator.

## Background & Motivation

Training branching policies or tuning solver parameters requires many instances, yet real MILPs from a single class can be hard to collect and share. Matching aggregate properties such as matrix dimensions and sparsity need not reproduce the organization of constraints a solver sees. For example, even with the same variable and nonzero counts, making a few constraints wider and overlapping changes which variables appear together. G2MILP and ACM-MILP edit existing instances but generally require retraining for a new class. MILP-Evolve diversifies problems by evolving programs, but it does not aim to match a given class.

The paper sets a more specific target: build a generator from a small reference set whose new instances resemble held-out instances in structure and solver behavior. If an agent edits the whole formulation program, changing constraint width can also entail checking indices, coefficients, and variable definitions. Even when the program runs, it can be hard to tell which change affected which statistic. By making intermediate structures explicit, the method can turn a diagnosis into a change to a connection or sampling parameter rather than another rewrite of the full program.

**Core idea**: express the generator as an executable graph of typed modeling primitives and adapters, then use reproducible diagnostic feedback to identify which graph structures or parameters to edit.

## Method

### Overall Architecture

MIGAR starts with a small set of target-class references and a shared initial generator. The Typed Motif-DAG makes the dependencies among structures, variables, and constraints explicit. After sampling from the initial graph, the system cycles through Rollout Diagnostics, Agent Proposal, and Instantiation and Validation. Each successor state goes to the next round. Once the budget is exhausted, the best recorded generator is returned and can be run with fresh seeds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference instances<br/>and initial generator"] --> B["Typed Motif-DAG"]
    B -->|After initial generation| C["Rollout Diagnostics"]
    C --> D["Agent Proposal"]
    D --> E["Instantiation and Validation"]
    E -->|Successor state| C
    E -->|At budget, select by score history| F["Reusable generator<br/>sample with new seeds"]
```

### Key Designs

**1. Typed Motif-DAG: put modeling decisions behind explicit interfaces**

A motif performs one of three local operations. A source motif builds a combinatorial structure, such as a graph, set system, or incidence relation. A variable motif creates indexed variable families from those objects and can register objective terms. A constraint motif emits groups of linear constraints. Nodes register intermediate objects and model elements in a shared context, and ports specify both a name and an object type. A linker adapts an upstream output to a downstream interface, for example by turning graph edges into groups of variable indices. Pure linkers only rearrange intermediate objects; coupling linkers can also register relations between variable families. Changing how variables are grouped therefore need not change the constraint emitter.

Each required input must have a single producer, though outputs can have multiple consumers. The graph must be acyclic, and port types and component checks must pass. Compatibility is checked mainly when objects are read or written, rather than by a complete static type system. All classes start from the same four-node graph: a source samples an Erdős–Rényi graph with 12 vertices and edge probability 0.2; a variable motif creates a binary variable per vertex; a linker turns each edge into a pair; and a constraint motif emits a mutual exclusion for each edge. The objective maximizes the number of selected vertices. The initial library contains 5 motifs and 3 linkers. This small independent-set generator is an executable starting point, not a warm start tailored to each of the six classes.

**2. Rollout Diagnostics: turn similarity gaps into local evidence for edits**

A summary score indicates the size of a gap but does not tell the agent whether to change graph density or coefficients. Rollout Diagnostics uses deterministic critics to compare current generated instances with diagnostic references. The default views cover size and variable or constraint types, coefficient statistics, bipartite graph structure, and a deterministic sample of constraints and objective terms. The initial critics cover 9 of the structural score's 11 statistics, excluding modularity and clustering. For example, if mean row degree matches but its spread does not, tuning overall density alone may not recover the tail of wide constraints.

Critics use PySCIPOpt to read instances and typically produce Markdown reports for individual pairs. The initial critics neither solve nor modify the instances. These reports serve a different purpose from independently computed batch validation scores: the former guide diagnosis, whereas the latter support comparisons across iterations and are not directly changed by editing or adding critics. The proposal agent cannot access the raw reference or held-out instances.

**3. Agent Proposal: edit parameters and connections before extending the component library**

Agent Proposal produces one successor generator per round. Given the current graph, available components, diagnostics, and iteration history, the coding agent can tune parameters, rewire ports, add or remove nodes, or replace components. If the library cannot express a needed structure, the agent can add a motif or linker. It can also add a critic to fill a diagnostic gap, but that critic only takes effect in the next rollout. The candidate graph and any new components must pass importability, contract, port compatibility, and instantiation checks. The system, not the language model's own judgment, checks whether an edit yields an executable generator.

The appendix illustrates this with Item Placement. The existing source samples incidences independently, so changing density affects degree variance. The new `RightRegularIncidence` has right-hand entities choose left-hand neighbors without replacement, allowing the variation in the selection count to be controlled separately. The original constraint motif also assigned the same weight and right-hand side throughout. The new `WeightedGroupAggregateConstraint` reads per-term weights from edge attributes and per-row right-hand sides from left-entity attributes. This allows different incidence topologies, coefficient distributions, and right-hand-side distributions without forcing one density parameter to account for all three.

**4. Instantiation and Validation: compare edits on the same seeds and select the best graph only at the end**

Instantiation and Validation starts from an empty context for each seed, executes components in a deterministic topological order, and assembles the accumulated variables, objective, and constraints. A failure during port access, validation, execution, or assembly invalidates the candidate. A well-formed MILP is not, on that basis alone, proven feasible and bounded. For a fixed graph, parameters, seed, and software environment, an instantiation is reproducible. Different seeds sample the distribution defined by the graph. The main experiments reuse seeds 0–49 every round to reduce score variation caused by changing the seeds themselves.

A valid successor becomes the next state even if its score falls. There is no parallel branching or rollback to the historical best at each step. Algorithm 1 generally selects the graph with the highest recorded overall validation score. The main experiments run for 10 iterations, select the round with the highest structural similarity, and then compare against the held-out test set. Here, training-free means that no generator weights are fitted for each target class; agent inference, repeated instantiation, and validation still incur costs.

### A Worked Example

The set covering example in Figure 3 shows how objects passed through ports become a formulation. Suppose the elements to cover are 1, 2, and 3. The candidate sets are $\{1,2\}$, $\{2,3\}$, and $\{1,3\}$, with costs 1, 2, and 1. `SetSystemSource` publishes the set system, incidences, and costs. `SetVariableFamily` creates one binary variable $y_j$ per candidate set and registers the objective $\min(y_1+2y_2+y_3)$.

`ElementSupportLinker` reverses the lookup from the elements contained in each set to the sets that cover each element. Element 2 is supported by sets 1 and 2, so `CoverageConstraint` emits $y_1+y_2\ge 1$ and handles the other elements in the same way. With a different set system, the source objects and support groups change, while the variable and constraint motifs remain reusable. This example illustrates one instantiation, not an ablation or a measured refinement trajectory on the dataset.

## Key Experimental Results

### Main Results

Each class has 50 reference instances. The learning baselines' `-S` variants use 1,000 training instances, and G2MILP and ACM-MILP use a constraint reconstruction ratio of 0.1. The reference and test splits are disjoint. The main experiments use Claude Opus 4.8 as the proposal model. Hardness is measured with single-threaded Gurobi 12.0.3. Mean solving time and mean branch-and-bound node count should be close to the references, not necessarily lower.

Appendix Eq. (11) divides the smaller value by the larger for each of 11 statistics of an instance pair and averages the resulting ratios. The set score averages over all cross-set pairs. The statistics cover density, degree means and standard deviations for both node types, means and standard deviations of nonzero matrix coefficients and right-hand sides, modularity, and clustering. The equation as printed does not specify how zero denominators are handled. Embedding similarity instead averages cross-set pairwise cosine similarities from the pretrained MILP-Retrieval embedding model; it is not the structural score.

Selected means from Table 1(a–b). Higher is better for both metrics. The strongest available baseline is chosen independently for each metric, so the two baseline entries in a row may refer to different methods.

| Dataset | MIGAR structural | Best baseline structural | MIGAR embedding | Best baseline embedding |
|---|---:|---|---:|---|
| IS | 0.988 | G2MILP-S 0.947 | 0.986 | ACM-MILP-S 0.939 |
| SC | 0.910 | ACM-MILP-S 0.893 | 0.968 | G2MILP 0.779 |
| CA | 0.984 | G2MILP-S 0.996 | 0.970 | ACM-MILP / ACM-MILP-S 0.970 |
| IP | 0.984 | G2MILP-S 0.241 | 0.995 | ACM-MILP-S 0.804 |
| WA | 0.929 | Bowly 0.324 | 0.974 | Bowly 0.191 |
| Anonymous | 0.930 | Bowly 0.271 | 0.761 | Bowly 0.215 |

On IP, MIGAR reaches 0.984 structural and 0.995 embedding similarity, versus 0.241 and 0.804 for the strongest available baselines. On WA and Anonymous, the learning baselines ran out of GPU memory during training, leaving only Bowly for comparison. G2MILP-S still leads in structural similarity on CA. In Table 1(c), MIGAR is closest to the reference in all six hardness statistics for the standard classes; for example, its SC solving time is 1.769 seconds versus 1.731 seconds for the reference.

Selected downstream means from Tables 2–3, shown as MIGAR / strongest non-MIGAR generation baseline (lower is better). SMAC3 uses 50 generated instances for 200 distinct configuration trials, then measures solving time on 1,000 held-out references. Predict-and-Search (PS) trains its graph neural network on 1,000 generated instances and is evaluated on held-out references. Table 3 does not label its metric in seconds.

| Downstream task | IS | SC | CA |
|---|---:|---:|---:|
| Gurobi tuning (seconds) | 0.189 / 0.203 | 0.901 / 0.838 | 0.129 / 0.142 |
| PS solving metric | 0.232 / 0.247 | 2.185 / 2.217 | 0.509 / 0.525 |

### Ablation Study

Table 4 summarizes ablations on the standard problems; the means are given below. Without Motif-DAG, the proposal stage directly edits one formulation program. Without Rollout Diagnostics, it still edits the graph but receives no rollout context.

| Config | Structural similarity | Embedding similarity | Note |
|---|---:|---:|---|
| Full model | 0.961 | 0.975 | Typed graph and diagnostic feedback |
| Without Motif-DAG | 0.919 | 0.928 | Direct formulation-program edits |
| Without Rollout Diagnostics | 0.391 | 0.458 | No rollout context |

### Key Findings

- Removing Rollout Diagnostics drops structural similarity from 0.961 to 0.391, a larger drop than replacing the graph with a formulation program. The ablation removes all rollout context, so it cannot isolate the contribution of any one critic.
- Similarity and downstream utility do not always move together. On SC, MIGAR leads on both similarity metrics and has the lowest PS score, but G2MILP yields a lower mean Gurobi time after tuning. Figure 4 shows that IP already attains high similarity after two rounds; this does not establish that two rounds suffice for every class.
- Appendix Table 8 counts refinement or training together with the time to generate 1,000 instances. On IS, MIGAR takes 1.2 hours versus 21.7 hours for ACM-MILP-S. This is a wall-clock comparison under the stated setup, not a general speed guarantee across problem classes.

## Highlights & Insights

- The generator, rather than a fixed instance, is the reusable artifact. Keeping the variable and constraint motifs fixed while swapping a linker lets researchers study how overlap or width of constraint groups affects the same solver.
- Separating diagnosis from measurement makes it possible to extend feedback without changing the selection criterion. Other optimization tasks could retain an independent validation metric and add discrepancy reports for structural properties difficult to diagnose from that metric alone.

## Limitations & Future Work

- The metrics observe structural summaries, embeddings, and a few aggregate measures of solver behavior. They do not establish feasible-region equivalence or agreement in the tails of the hardness distributions. Future evaluations could report infeasibility rates, timing quantiles, and results across solvers and seed batches.
- Downstream gains are reported only on the standard problems, and the harder classes lack runnable strong learning baselines. Appendix Table 9 also shows sensitivity to the proposal model, with no one model leading on every metric. Comparisons at matched budgets and across multiple seed batches would clarify generator stability and cost.

## Related Work & Insights

- **vs G2MILP / ACM-MILP**: These methods reconstruct constraints or edit constraint groups in reference instances, whereas MIGAR changes a generator that can be sampled again. The former inherit most reference structure; the latter can edit a local modeling rule that applies every time an instance is sampled.
- **vs MILP-Evolve / MILP-Retrieval**: The former evolves formulation programs for broader problem coverage, while the latter retrieves and tunes candidates from an existing library. MIGAR instead matches a designated reference class using a compositional generator. MILP-Retrieval's pretrained embedding is used separately for evaluation.

## Rating

- Novelty: 4/5. Moving from one formulation program to a typed, resampleable graph gives edits a well-defined granularity.
- Experimental Thoroughness: 4/5. The study covers complex problems, ablations, and two downstream tasks, though some complex classes lack strong baselines.
- Writing Quality: 4/5. The set covering and appendix examples clarify the interfaces; edge cases of the structural metric remain under-specified.
- Value: 4/5. The method provides reusable and inspectable instance generation for solver research with scarce references.
