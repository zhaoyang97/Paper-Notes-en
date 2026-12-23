---
title: >-
  [Paper Note] Measuring Combinatorial Creativity in LLMs
description: >-
  [ICLR 2027][LLM Evaluation][Combinatorial Creativity] Introduces Kombine, an open-ended benchmark for association, analogy, conceptual blending, and concept invention across 35 LLMs and 75 humans, exposing an abstraction bottleneck and inventive homogeneity.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Combinatorial Creativity
  - Conceptual Blending
  - Analogical Reasoning
  - Inventive Homogeneity
date: 2026-12-19
content_hash: e38f40dc6741652b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_combinatorial_creativity_in_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_combinatorial_creativity_in_llms/) for clean math rendering, diagrams, and cross-venue search.

# Measuring Combinatorial Creativity in LLMs

**Conference**: ICLR 2027  
**arXiv**: [2509.21043](https://arxiv.org/abs/2509.21043)  
**OpenReview**: [https://openreview.net/forum?id=pO7UlTVbOI](https://openreview.net/forum?id=pO7UlTVbOI)  
**Area**: LLM Evaluation  
**Keywords**: Combinatorial Creativity, Benchmark Evaluation, Conceptual Blending, Analogical Reasoning, Inventive Homogeneity  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_combinatorial_creativity_in_llms/](https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_combinatorial_creativity_in_llms/)  

## TL;DR
This paper introduces **Kombine**, an open-ended combinatorial creativity benchmark covering remote association, analogical structure mapping, conceptual blending, and concept invention across 35 LLMs and 75 human participants, revealing an abstraction bottleneck in blending, pronounced inventive homogeneity across models, and complementary semantic spaces between humans and LLMs.

## Background & Motivation
Combinatorial creativity—combining familiar ideas in unfamiliar ways—drives scientific breakthroughs, technological invention, and artistic innovation. Cognitive science organizes this capacity around three core mechanisms: remote **association**, which bridges distant concepts; **analogy**, which aligns relational structure across domains to project knowledge from a source to a target; and **conceptual blending**, which abstracts a shared generic space from two inputs and fuses them into a new concept with emergent properties. As LLMs are increasingly deployed for scientific ideation and design exploration, rigorous measurement of these combinatorial faculties has become essential.

Existing evaluation instruments fall short of capturing open-ended creative discovery. Classical psychometric tests such as the Remote Associates Test (RAT) and Divergent Association Test (DAT) either collapse creativity into closed-ended convergent recall or exhibit weak external validity for predicting real-world LLM performance in scientific ideation and creative writing. Meanwhile, recent NLP benchmarks for association or analogy (e.g., CREATE, E-KAR) rely on entity pairs with pre-existing known links, testing recognition rather than genuine discovery, while omitting originality scoring and leaving conceptual blending largely unmeasured at scale.

To mirror scientific discovery—where value lies in forging previously unestablished links across distant fields—an evaluation framework must pair unrelated cross-domain entities at random and jointly evaluate utility, surprise, originality, and emergent concept invention. **Core idea: construct Kombine over randomly paired cross-domain Wikidata entities using unified triple-based formulations for association, analogy, and conceptual blending, paired with embedding-based originality, a multi-LLM judge panel, and a formal "inventive multiples" metric to diagnose capability limits, homogeneity, and human-AI differences.**

## Method

### Overall Architecture
Kombine samples 283 recognizable entities across 21 balanced domains from Wikidata and pairs entities $(u, v)$ from different domains with no established direct relationship. Models and human participants tackle three open-ended tasks: discovering multiple factual triple paths connecting $u$ and $v$ (Association), constructing relation-aligned dual paths to project an unmapped source concept into a novel target-domain invention (Analogy), and abstracting a shared generic space to fuse both inputs into a single concept with tagged inherited, shared, and emergent properties (Blending). Outputs are evaluated through factuality checks, embedding-distance metrics, and a three-LLM judge panel, followed by cross-model inventive homogeneity analysis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cross-Domain Entity Pool<br/>283 Wikidata entities across 21 domains"] --> B["Unified Combinatorial Tasks<br/>Association / Analogy + Invention / Blending"]
    B --> C["Multi-Dimensional Scoring<br/>Utility + Surprise + Originality + Emergence"]
    B --> D["Inventive Multiples Metric<br/>Cross-model property overlap analysis"]
    C --> E["35 LLMs vs. 75 Humans<br/>Leaderboard + Bottlenecks + Semantic Space"]
    D --> E
```

### Key Designs

**1. Cross-Domain Entity Pool: Preventing Closed-Ended Memorization**

Prior association and analogy benchmarks typically filter for entity pairs with known connectivity, allowing models to succeed through factual recall rather than creative discovery. Kombine constructs a pool $\mathcal{C}$ of 283 high-recognizability entities from Wikidata (median 164 Wikimedia sitelinks, minimum 78, compared with a median of 0 for uniformly sampled Wikidata entries), balanced across 21 domains (10–16 entities each, spanning science, mathematics, technology, biology, medicine, art, music, literature, philosophy, economics, and everyday objects). Every test item pairs two entities $(u, v)$ drawn from distinct domains, placing both models and humans in an open-ended discovery regime closer to real-world ideation.

**2. Unified Combinatorial Tasks: Triple-Based Formalization of Association, Analogy, and Blending**

To keep all three tasks open-ended yet auditable, Kombine represents responses as structured entity-relation-entity triples $t=(c,r,c') \in \mathcal{C}\times\mathcal{R}\times\mathcal{C}$. In **Association**, models generate as many distinct, factual multi-hop paths from $u$ to $v$ as possible, rewarding remote cross-domain hops and uncommon intermediate concepts. In **Analogy**, models build two equal-length factual paths $p_u$ and $p_v$ starting from $u$ and $v$ that share the *exact same* relation sequence at every step, inducing a structure mapping $M^{u,v}(a_i) := b_i$; they then pick a real source-domain concept $\varphi$ lacking a counterpart in the target domain and project its factual triples across $M^{u,v}$ to invent a novel target concept $h \leftarrow M[\varphi]$.

In **Blending**, models first articulate a specific, non-vacuous generic space $g$—an abstract schema genuinely instantiated by both $u$ and $v$ rather than a trivial truism or conjunction—and then fuse them into a single concept $b$ described by 4–6 tagged triples. Tags distinguish structure inherited solely from one input (`u` or `v`), a single slot jointly organized by both inputs (`uv`), and emergent properties true of the blend but of neither input alone (`emergent`). Following Fauconnier and Turner's taxonomy, blends are classified into single-scope (no genuine `uv` slot), double-scope (at least one `uv` slot), and double-scope emergent (both `uv` and `emergent`).

**3. Multi-Dimensional Scoring: Utility Gating, Embedding Originality, and Judge Panel**

All three tasks are scored on utility, surprise, and originality, with strict utility gating: any artifact that fails task validity (hallucinated triples, misaligned analogy relations, or an invalid generic space) receives zero across all dimensions. Factuality is checked per triple by Claude Haiku 4.5. Originality is measured using `all-MiniLM-L6-v2` embeddings: for each added entity or relation $e \in \mathcal{R}\cup\mathcal{C}\setminus\{u,v\}$, its originality $\rho(e)$ is the mean cosine distance to its $m=5$ nearest neighbors among all distinct added elements produced by all models (or humans) on the same item, averaged over the artifact. For concepts invented via analogy and blending, a three-LLM panel (Claude Haiku 4.5, GPT-o3, and GPT-5.4) evaluates emergent coherence/feasibility $V$ and semantic integration quality $Q$, aggregated by their mean.

**4. Inventive Multiples Metric: Quantifying Cross-Model Homogeneity**

Motivated by evidence that LLMs homogenize on open-ended tasks and inspired by "scientific multiples" in the science of science, the authors formalize $\tau$-inventive multiples to measure how often different models independently invent near-identical concepts for the same input pair $(u, v)$. Representing each invented concept by its set of `(relation, object)` property tuples $P=\{p_j\}_{j=1}^k$, two properties are deemed semantically indistinguishable when their embedding cosine similarity exceeds a high threshold:

$$\cos\big(\phi(p), \phi(p')\big) \ge \theta$$

Here $\theta = 0.674$ corresponds to the 99th percentile of cosine similarity across all property pairs. Two concepts $a$ and $a'$ invented for the same item form a $\tau$-inventive multiple if at least $\tau$ distinct properties of $a$ match unique, semantically indistinguishable counterparts in $a'$. This formulation isolates how task type and model family influence conceptual convergence.

### A Worked Example
For the blending item `Adam Smith + Bacteria`, `claude-opus-4.5` abstracts the generic space $g$ as "autonomous agents whose local signals generate collective order without central control"—capturing both invisible-hand markets and bacterial quorum sensing. It then invents `market colony`, specified by six tagged triples: two `[uv]` shared-slot properties (coordinates through local signals; produces emergent efficiency), one `[u]` property (specializes via division of labor), one `[v]` property (adapts through replication), and two `[emergent]` properties (evolves its exchange protocols; spreads practices contagiously). The panel verifies the generic space, coherence, and double-scope emergent structure.

For the analogy item `The blue whale :: The mattress`, `claude-fable-5` aligns two three-hop paths with identical relations `(covered by, hosts, feed on)` (whale $\to$ epidermis $\to$ barnacles $\to$ plankton vs. mattress $\to$ ticking $\to$ dust mites $\to$ skin flakes). It then selects `vacuum cleaner` from the mattress domain and projects its triples—removing dust mites, cleaning ticking, maintaining the mattress—across the mapping to invent `whale groomer drone` (removing barnacles, cleaning epidermis, maintaining the blue whale).

## Key Experimental Results

### Main Results
The benchmark evaluates 35 frontier and open-weight LLMs (sampled at $T=0.9$, top-$p$ and top-$k$ disabled, default reasoning level) alongside 75 English-speaking adults recruited via Prolific after AI-usage screening (5 items per task per participant). The table below reports top-ranked models, the lowest-scoring LLM, and human performance (% of maximum equal-weight composite):

| Rank | Model / Group | Overall (%) | Association (%) | Analogy (%) | Blending (%) |
|------|---------------|-------------|-----------------|-------------|--------------|
| 1 | gpt-5.6-sol | **55.2** | 45.4 | 55.4 | **64.8** |
| 2 | gpt-6-astra | 54.4 | 45.6 | 61.1 | 56.5 |
| 3 | claude-opus-4.6 | 52.0 | **51.4** | **63.1** | 41.4 |
| 4 | gemini-3.1-pro | 48.7 | 39.1 | 47.3 | 59.5 |
| 5 | claude-fable-5 | 48.1 | 47.3 | 51.3 | 45.7 |
| 6 | grok-4.6 | 47.6 | 47.8 | 60.1 | 35.0 |
| 35 | phi-4 | 17.4 | 21.9 | 26.0 | 4.4 |
| 36 | Humans (N=75) | 13.7 | 14.7 | 19.1 | 7.4 |

Task-level utility rates and inventive homogeneity statistics across all 2,070 LLM-invented concepts (7,868 properties) highlight where models struggle and converge:

| Evaluation Facet | Metric Definition | LLM Mean / Stat | Human / Baseline | Key Takeaway |
|------------------|-------------------|-----------------|------------------|--------------|
| Association Utility | Valid factual path rate (%) | 59.0 | 22.1 | LLMs lead by +36.9 pp |
| Analogy Utility | Valid structure mapping rate (%) | 53.4 | 32.9 | Humans find analogy easier than association |
| Blending Utility | Valid generic space rate (%) | 43.4 | 12.8 | Hardest task for both; 10–16 pp drop for LLMs |
| Conditional Blend Coherence | Coherent blend given valid generic space | 97.1% | — | Bottleneck is abstraction, not elaboration |
| Task Multiple Rate ($\tau=2$) | Blending vs. Analogy multiple rate | 37.3% (Blend) | 2.6% (Analogy) | **14.3×** higher reuse on blends |
| Family Multiple Rate ($\tau=2$) | Same-provider vs. Cross-provider pairs | 9.3% (Same) | 4.1% (Cross) | **2.3×** higher reuse within same provider |

### Ablation Study
Because Kombine relies on LLM judges and dense embeddings, the authors run reliability, human corroboration, and encoder-swap checks (Tables 6, 11, and 12):

| Validation Axis | Setup / Comparison | Measured Result | Note |
|-----------------|--------------------|-----------------|------|
| Judge Reliability (Blending) | 3-LLM panel ICC(2,3) ($n=1,023$) | $Q(c')$: 0.67 / $G(g)$: 0.67 / $V(c')$: 0.48 | Good for integration & generic space; fair for coherence |
| Judge Reliability (Analogy) | 3-LLM panel ICC(2,3) ($n=1,023$) | $Q(h)$: 0.56 / $V(h)$: 0.55 | Fair reliability by Cicchetti criteria |
| Blind Human Corroboration | 60 items (150 judgments) vs. panel | 66% majority; **75%** on unanimous items | Unanimous-subset ranking matches full board ($\rho=0.945$) |
| Embedding Encoder Swap | MiniLM vs. BGE-small / E5-small | Overall Spearman $\rho \ge \mathbf{0.998}$ | Per-task $\rho \in [0.996, 0.999]$; highly robust |
| Cross-Encoder Predictive Check | Association originality vs. 6 other facets | Mean $\bar{r} = 0.41\text{–}0.48$ across 9 pairs | Rules out shared embedding geometry artifacts |

### Key Findings
- **An abstraction bottleneck governs blending difficulty**: Across 35 LLMs, mean utility on blending (43.4%) lags association (59.0%) and analogy (53.4%) by 10–16 percentage points. Every item had at least one model discover a valid generic space, and once a valid generic space is found, models produce a coherent blended concept 97.1% of the time—pinpointing high-level abstraction rather than downstream elaboration as the primary failure mode.
- **Association originality is the strongest cross-task predictor**: Models that discover more original remote associations also achieve higher analogy originality ($r=0.73$), analogy surprise ($r=0.63$), blend surprise ($r=0.50$), blend utility ($r=0.48$), and blend originality ($r=0.42$), with the highest mean cross-task correlation ($\bar{r}=0.47$), aligning with Mednick's associative theory of creativity.
- **Substantial inventive homogeneity across models**: Roughly one in five invented concepts (19.9%, 412/2,070) is a $\tau=2$ inventive multiple reusing at least two semantically indistinguishable properties from another model. Blends trigger multiples 2.6× more often than analogies at $\tau=1$ (94.7% vs. 36.3%) and 14.3× more often at $\tau=2$ (37.3% vs. 2.6%). Within-provider convergence is strongest for DeepSeek (+12.2 pp above cross-provider baseline) and Anthropic (+11.1 pp), while OpenAI models sit 1.4 pp below baseline.
- **Divergent difficulty profiles and semantic spaces between humans and LLMs**: Humans score below nearly every LLM on all three tasks, yet show an inverted ordering between association and analogy—humans succeed more often on analogy than association (32.9% vs. 22.1%), whereas LLMs show the reverse (59.0% vs. 53.4%). WordNet category analysis confirms that LLMs lean on named people (+5.2 pp), places (+3.6 pp), and creation/cognition/transformation verbs, whereas humans rely on physical objects (+3.0 pp), states, feelings, and motion or stative relations (+7.6 pp), occupying distinct regions in embedding space.

## Highlights & Insights
- **Structured triple unification of cognitive creativity theories**: By casting association, analogy, and conceptual blending into auditable triple formats with explicit `[u]`/`[v]`/`[uv]`/`[emergent]` tags, Kombine bridges cognitive science theory and scalable LLM evaluation without collapsing open-ended ideation into multiple-choice recognition.
- **Isolating the abstraction bottleneck via conditional accuracy**: Contrasting the 43.4% generic-space discovery rate against the 97.1% conditional coherence rate turns a vague "LLMs struggle at blending" observation into a sharp diagnostic target for future reasoning, abstraction, and co-creativity methods.
- **Property-level $\tau$-inventive multiples for collective diversity auditing**: Evaluating individual model leaderboards hides population-level collapse; adapting the science-of-science concept of multiples into an embedding-based property overlap metric provides a reusable tool for auditing diversity in scientific hypothesis generation and multi-agent ideation.

## Limitations & Future Work
- **General-public human baseline rather than domain experts**: The 75 Prolific participants do not represent peak human performance from practicing scientists, inventors, or artists; benchmarking domain specialists on discipline-specific entity graphs remains an important next step.
- **Text-only, two-input scope and judge reliability ceiling**: Kombine restricts blending to two textual inputs and does not cover visual, musical, or multi-space blends. Moreover, three-judge panel reliability is only fair on several dimensions (e.g., 0.48 ICC on blend emergent utility), and blind human corroboration was performed by a single author on 60 items rather than a multi-annotator pool.
- **Unverified human-AI co-creation workflows**: Although embedding and WordNet analyses demonstrate that humans and LLMs explore complementary semantic regions, the study stops short of testing interactive human-AI collaboration protocols to verify whether combining both actually mitigates the abstraction bottleneck and inventive homogeneity.

## Related Work & Insights
- **vs CREATE (Wadhwa et al., 2026)**: CREATE evaluates associative creativity over real-world entities using a similar factuality judge, but pre-filters for entities with known connectivity and omits originality scoring; Kombine samples unrelated cross-domain pairs, introduces neighbor-distance originality, and extends evaluation to analogical invention and conceptual blending.
- **vs PopBlends (Wang et al., 2023) & Song et al. (2025)**: Prior conceptual blending studies focused on small-scale ideation or noun-phrase combinations showing weak emergent properties; Kombine scales conceptual blending into a 35-model benchmark with human comparison, isolating generic-space abstraction as the core bottleneck and uncovering 14.3× higher homogeneity on blends than analogies.
- **vs Artificial Hivemind (Jiang et al., 2026) & NoveltyBench (Zhang et al., 2025)**: While prior work documented homogenization in open-ended LLM text generation, Kombine extends homogeneity analysis to structured concept invention via $\tau$-inventive multiples, revealing strong task-level and provider-level convergence patterns.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First large-scale open-ended benchmark unifying association, analogy, conceptual blending, and cross-model inventive homogeneity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 35 LLMs and 75 human participants with judge ICC analysis, blind human corroboration, and multi-encoder robustness checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Cleanly bridges cognitive science theory, formal definitions, concrete examples, and empirical diagnostics.
- Value: ⭐⭐⭐⭐⭐ The abstraction bottleneck, inventive homogeneity, and human-AI semantic complementarity findings directly inform AI-for-science and co-creative system design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ICLR 2027\] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)
- [\[ICLR 2027\] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds](explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds.md)
- [\[ICLR 2026\] Can LLMs Refuse Questions They Do Not Know? Measuring Knowledge-Aware Refusal in Factual Tasks](../../ICLR2026/llm_evaluation/can_llms_refuse_questions_they_do_not_know_measuring_knowledge-aware_refusal_in_.md)
- [\[ICLR 2027\] Evaluating Alignment of Behavioral Dispositions in LLMs](evaluating_alignment_of_behavioral_dispositions_in_llms.md)

</div>

<!-- RELATED:END -->
