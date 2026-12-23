---
title: >-
  [Paper Note] TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning
description: >-
  [AAAI 2027][Model Compression][Fine-tuning Data Selection] TAIL uses paired forward passes and token-level attention to select fine-tuning data without generating answers during selection.
tags:
  - AAAI 2027
  - Model Compression
  - Fine-tuning Data Selection
  - In-context Learning
  - Teacher Forcing
content_hash: f3ec7231b292221b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio/) for clean math rendering, diagrams, and cross-venue search.

# TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.11042](https://arxiv.org/abs/2612.11042)  
**Area**: LLM Efficiency  
**Keywords**: fine-tuning data selection, in-context learning, teacher forcing, token-level attention  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio/](https://en.papernotes.org/AAAI2027/llm_efficiency/tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio/)  

## TL;DR

TAIL scores reference answers in two forward passes, with and without a demonstration, and weights the differences by attention to select fine-tuning data, reducing selection overhead while remaining competitive on several evaluated tasks.

## Background & Motivation

Task-specific fine-tuning need not use the entire training set. The challenge is that filtering the data can cost more than it saves. GraNd estimates example value through gradient norms, which require back-propagation for candidate examples. Data Whisperer instead uses in-context learning (ICL) to test whether a candidate demonstration helps answer a query, but it still generates responses token by token and scores them with task metrics.

When the queries come from a labeled training set, the reference responses are already available. Instead of asking what answer the model would generate with a demonstration, one can ask whether the demonstration makes the correct next token more likely given the same correct prefix. This removes decoding from selection and brings scoring closer to the supervised fine-tuning objective. But a response may contain both routine formatting and tokens that determine its content, and uniform averaging gives both the same influence on the ranking.

**Core Idea**: use each candidate as a demonstration for one semantically related query, measure the change in log-likelihood of its reference tokens, and weight those changes by how much attention each token pays to the demonstration.

## Method

### Overall Architecture

TAIL takes a target large language model, a training pool with reference responses, and a selection budget. It runs nearest-neighbor query retrieval, paired likelihood probing, and attention-guided aggregation to produce a fine-tuning subset. The fine-tuned model still predicts on the original task; test-time requests need not include the demonstrations or reference answers used for scoring.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Labeled training pool"] --> B["Nearest-neighbor<br/>query retrieval"]
    B --> C["Paired likelihood probing"]
    C -->|Likelihood differences and attention| D["Attention-guided<br/>aggregation"]
    D --> E["Subset under the budget"]
    E --> F["LoRA fine-tuning"]
```

### Key Designs

**1. Nearest-neighbor query retrieval: test each candidate on a related example**

Each training example takes a turn as the candidate. TAIL embeds only the inputs, retrieves one other example from the training pool by cosine similarity, and excludes the candidate itself. The default encoder is Harrier-OSS-v1-0.6B. Retrieval does not depend on response overlap; the retrieved reference response is used only after the query has been chosen.

A low score on an unrelated query may indicate that the demonstration was used in the wrong place rather than that the candidate has little training value. Choosing a near neighbor makes the single probe more likely to produce a useful signal, but measures local usefulness rather than coverage of the whole task.

**2. Paired likelihood probing: keep the correct prefix fixed and vary the demonstration**

For the same query, the target model scores the reference response with and without the candidate demonstration and takes the difference in log-likelihood for each token. The task instruction and query input are shared across conditions; the demonstration adds the candidate input and response. Let $C_i^+$ and $C_i^-$ denote the two prompts, $y_{i,t}$ the reference token at position $t$, and $y_{i,<t}$ its correct prefix. Combining Equations (4) and (5) gives:

$$
u_{i,t}=\log p_M(y_{i,t}\mid C_i^+,y_{i,<t})-\log p_M(y_{i,t}\mid C_i^-,y_{i,<t}).
$$

Teacher forcing gives both conditions the same correct response history, preventing early generation errors from affecting the comparison at later positions. A positive value means the demonstration increased that token's probability; a negative value means it interfered. The two conditions can be batched. Selection neither updates the target model nor requires token-by-token decoding. It measures the demonstration's local utility in the prompt, not the gain from an actual gradient update on the candidate.

**3. Attention-guided aggregation: emphasize likelihood changes linked to the demonstration**

TAIL reads self-attention from a selected layer of the target model in the forward pass with the demonstration. Following Equation (6), for each reference-response token it starts from the preceding position $t-1$ that predicts it and sums attention directed to the candidate span across all heads and span positions to obtain $a_{i,t}$. This does not reweight tokens within the candidate; it decides which likelihood changes across response positions should contribute more to the score.

Let $T_i$ be the set of query-response positions and $\beta$ the weight sharpness parameter. Equations (7) and (8) can be combined as:

$$
s_i=\sum_{t\in T_i}\frac{\exp(\beta a_{i,t})}{\sum_{r\in T_i}\exp(\beta a_{i,r})}\,u_{i,t}.
$$

The main experiments default to $\beta=5$; setting it to $0$ recovers uniform averaging. Higher attention amplifies negative as well as positive increments, so attracting attention alone does not produce a high score. Attention is a dependency proxy here, not causal attribution. TAIL ranks candidates in descending order and retains the top $\lfloor\rho N\rfloor$, where $N$ is the pool size and $\rho$ the budget fraction. For CLINC150, the comparison imposes the same near-equal per-label quotas across methods.

### A Worked Example

Consider dialogue summarization. For a training dialogue paired with a summary, retrieve another similar training dialogue. Score the latter's reference summary under both conditions. If the demonstration raises the probability of a token describing an event but lowers the probability of a formatting token, both changes remain visible.

Suppose only two tokens are compared, with likelihood increments of $0.4$ and $-0.2$ and aggregation weights of $0.75$ and $0.25$. The weighted score is $0.25$, compared with a uniform mean of $0.10$. These are illustrative values, not measurements; actual selection ranks examples by their aggregate scores rather than filtering on a single token.

### Loss & Training

Selection and training costs are counted separately. The study first runs TAIL within the training pool, then trains LoRA adapters on the selected subsets with identical settings; the selection score is not added to the fine-tuning loss. Training uses 5 epochs, a learning rate of $10^{-4}$, an effective batch size of 8, AdamW, linear warmup, cosine decay, and bf16. LoRA uses rank 8 and scaling factor 16 on the Q, K, V, and output projections of attention.

## Key Experimental Results

### Main Results

The paper evaluates Qwen2.5-7B-Instruct, Llama-3-8B-Instruct, and Mistral-Nemo-Instruct-2407. The excerpt below covers Llama-3-8B-Instruct at a 10% budget (Table 1, means over three independent runs). The strongest comparator is the best non-TAIL method at the same budget in Table 1; full-data fine-tuning is a separate reference.

| Dataset | Metric | TAIL | Strongest comparator | Difference | Full-data fine-tuning |
|---|---|---:|---|---:|---:|
| BioInstruct | ROUGE-L | 43.47 | Data Whisperer 42.77 | +0.70 | 44.88 |
| DialogSum | ROUGE-L | 38.56 | GraNd 39.71 | -1.15 | 40.04 |
| CLINC150 | Exact-match accuracy (%) | 81.80 | Data Whisperer 77.45 | +4.35 percentage points | 91.45 |

The cost comparison at the same model and budget comes from Figure 2 (total time includes selection and fine-tuning) and Table 2 (peak GPU memory covers selection only). These measure different stages.

| Dataset | TAIL total time (min) | Data Whisperer total time (min) | TAIL peak GPU memory (GB) | Data Whisperer peak GPU memory (GB) |
|---|---:|---:|---:|---:|
| BioInstruct | 32.8 | 160.9 | 18.85 | 38.83 |
| DialogSum | 25.4 | 112.6 | 20.34 | 45.76 |
| CLINC150 | 8.8 | 10.5 | 16.21 | 38.68 |

### Ablation Study

These Llama-3-8B-Instruct results come from Table 3 at a 10% budget. Removing attention-guided aggregation (AGA) retains paired likelihood probing and makes the token weights uniform.

| Dataset | Random | w/o AGA | Shallow | Middle | Deep |
|---|---:|---:|---:|---:|---:|
| BioInstruct | 42.26 | 43.08 | 43.22 | 43.47 | 43.21 |
| DialogSum | 38.12 | 38.35 | 38.51 | 38.56 | 38.64 |
| CLINC150 | 76.26 | 80.92 | 80.05 | 81.80 | 82.05 |

### Key Findings

- With Llama-3-8B-Instruct at a 10% budget, TAIL increased CLINC150 exact-match accuracy from Data Whisperer's 77.45% to 81.80%, still below the full-data score of 91.45%. GraNd had the higher mean on DialogSum in the same setting, so the first comparison does not imply a universal lead.
- In the representative BioInstruct setting, the authors report a 7.16-fold selection speedup over Data Whisperer, not an end-to-end speedup. Figure 2 shows total times of 32.8 and 160.9 minutes, respectively. Table 2 shows 51.45% lower peak GPU memory during selection.
- Middle-layer attention beat uniform aggregation in all 11 task–budget combinations in Table 3, but was not the best layer in every combination. Appendix Table 5 shows that CLINC150 at a 5% budget scored 70.75% at $\beta=5$ and 61.22% at $\beta=100$. Concentrating weight on fewer tokens does not reliably help.
- The nearest-neighbor variant in Figure 4b consistently outperformed random and far-neighbor queries in the reported comparisons. Appendix Table 9 also shows that AGA can add overhead: BioInstruct selection time rose from 18.10 to 20.78 minutes.

## Highlights & Insights

- The most reusable design replaces scoring after generation with paired forward scoring of reference responses. It requires reference answers, but removes step-by-step decoding and task-metric computation from candidate evaluation.
- The method separates whether the demonstration changes the prediction from whether that change occurs at a position where the model attends to the demonstration. Likelihood differences give the direction and attention gives the weight, making uniform aggregation an interpretable control.
- Whether data selection pays off depends on total selection and training time. A more complex selection signal is worthwhile only if it yields enough training savings or quality gains to justify its cost.

## Limitations & Future Work

- Each candidate has only one query and is ranked independently. A single neighbor may not be representative, and high-scoring candidates may duplicate one another. Averaging over multiple neighbors or enforcing coverage could be tested at the same budget, with retrieval and scoring overhead counted.
- Teacher-forced scores do not capture compounding errors during free generation or guarantee equally large gains after fine-tuning. A more direct test would measure the relationship between candidate ranking and actual gains from small fine-tuning runs.
- Efficiency depends on the evaluated models and implementation and does not establish costs at longer context lengths or larger pool sizes. Selection still scans candidates and reads internal attention; the complete method does not directly apply to interfaces that only return text.

## Related Work & Insights

- **vs Data Whisperer**: both probe example value through in-context demonstrations. Data Whisperer generates answers and applies task metrics; TAIL substitutes reference-token likelihood differences and weights them at the token level.
- **vs Nuggets**: Nuggets counts the fraction of anchors whose mean response likelihood improves. TAIL uses one semantic neighbor and keeps signed changes per token, offering a more local measure that reveals which parts of an answer improve or worsen.
- **vs GraNd**: GraNd uses gradient norms to probe the optimization process. TAIL is cheaper to score because it avoids gradients, but trails GraNd at several DialogSum budgets, so both task scores and costs matter.

## Rating

- Novelty: 4/5. Paired likelihood and token-level attention work together in a clear way, although neither ingredient is new.
- Experimental Thoroughness: 4/5. The task, model, and budget comparisons are broad, but costs and generalization at other scales remain open.
- Writing Quality: 4/5. The paired conditions, weight sharpness, and resource measures are clearly defined.
- Value: 4/5. The method provides a usable approach to data selection for labeled tasks and reports the associated costs clearly.
