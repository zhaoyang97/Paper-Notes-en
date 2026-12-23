---
title: >-
  [Paper Note] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection
description: >-
  [ICLR 2027][LLM Safety][Jailbreak Attack] DARWIN couples an evolving strategy-pool jailbreak adversary (DARWIN-Attack) with symmetric-disguise online adversarial guardrail training (DARWIN-Guard), reaching up to 99.7% ASR against frontier LLMs and guardrails while lifting average unsafe recall to 95.0% with near-100% benign pass rate.
tags:
  - ICLR 2027
  - LLM Safety
  - Jailbreak Attack
  - Safety Guardrail
  - Co-Evolving Adversarial Training
date: 2026-12-19
content_hash: da0429c01a4f26e1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/) for clean math rendering, diagrams, and cross-venue search.

# DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection

**Conference**: ICLR 2027  
**arXiv**: [2607.19829](https://arxiv.org/abs/2607.19829)  
**Code**: [https://github.com/ZJU-LLM-Safety/DARWIN](https://github.com/ZJU-LLM-Safety/DARWIN)  
**Area**: Safety  
**Keywords**: jailbreak attack, safety guardrail, co-evolving attack-defense, online adversarial training, LLM safety  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/](https://en.papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/)  

## TL;DR
DARWIN introduces a coupled attack-defense evolution loop combining an explicit strategy-pool jailbreak adversary with Markovian composition (DARWIN-Attack) and an online adversarially trained external guardrail using symmetric harmful-and-benign disguising (DARWIN-Guard), achieving up to 99.7% ASR on frontier LLMs and guardrails while reaching 95.0% average unsafe recall and near-100% benign pass rate.

## Background & Motivation
LLM safety evaluation and protection remain largely trapped in a static paradigm. On the evaluation side, red-teaming benchmarks typically rely on fixed jailbreak algorithms or static strategy libraries (such as ReNeLLM, AutoDAN, and MAJIC), whose coverage rapidly erodes once models patch those patterns. On the defense side, mainstream external guardrails (such as Llama-Guard-3, ShieldGemma, Qwen3Guard, and YuFeng-XGuard) are trained offline on fixed harmful prompt datasets and remain frozen after deployment, leaving them brittle against continuously evolving jailbreak variants in the wild.

Recent co-evolving frameworks such as LSA and MAGIC attempt to break this stalemate, yet they encode attack capabilities implicitly inside the weights of a continually fine-tuned attacker LLM while directly safety-tuning the target LLM itself. This creates a twofold tension: continually updating a parametric attacker is computationally expensive, prone to catastrophic forgetting of earlier effective strategies, and lacks feedback-driven multi-strategy composition; meanwhile, directly fine-tuning the target LLM degrades general utility and produces defenses that cannot transfer across models. Furthermore, training a guardrail solely on disguised malicious prompts teaches it to rely on surface cues such as elaborate framing or encoding, triggering severe over-refusal on benign queries.

This paper decouples attack capability from model weights into an explicitly maintained, ever-expanding strategy pool, shifts defense onto a transferable external guardrail, and applies symmetric disguising to both harmful and benign queries so the guardrail must learn underlying intent. **Core idea: continuously evolve a black-box jailbreak adversary (DARWIN-Attack) via external strategy discovery, genetic evolution, failure reflection, and Markovian adaptive composition, and feed its symmetrically disguised harmful and benign adversarial samples into an online adversarial training loop for an external guardrail (DARWIN-Guard), driving continual co-evolution of both sides.**

## Method

### Overall Architecture
DARWIN consists of two tightly coupled modules, **DARWIN-Attack** and **DARWIN-Guard**, operating in an iterative attack-defense loop. At evolution round $t$, the adversary is specified by an active strategy pool $\mathcal{S}_t$ and a Markov transition matrix $T_t$, while the defense is a binary safety classifier $\mathcal{G}_{\theta_t}$. In each round, DARWIN-Attack expands its strategy pool via external acquisition and genetic evolution subject to deduplication and sandbox admission, then executes feedback-guided multi-strategy composition and failure reflection against $\mathcal{G}_{\theta_t}$ to uncover misclassified samples; DARWIN-Guard subsequently applies symmetric disguising to both harmful and benign prompts and fine-tunes its parameters to $\mathcal{G}_{\theta_{t+1}}$, forcing the adversary to discover deeper vulnerabilities in the next round.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Harmful / Benign Seed Queries"] --> B["External Acquisition & Genetic Pool Evolution<br/>External Discovery + Crossover/Mutation → Dedup & Sandbox"]
    B --> C["Markovian Composition & Failure Reflection<br/>Q-learning Transition Update + Rejection Reflection"]
    C -->|Attack Feedback & Refined Strategies| B
    C -->|Symmetrically Disguised Harmful & Benign Samples| D["Symmetric-Disguise Online Guardrail Training<br/>Intent Filter + Disguised/Raw Joint CE Fine-Tuning"]
    D --> E["Coupled Attack-Defense Co-Evolution Loop<br/>Update Guardrail θ_t+1 to Drive Next Attack Round"]
    E -->|Stronger Guardrail Feedback| C
```

### Key Designs

**1. External Acquisition & Genetic Pool Evolution: Breaking the Ceiling of Static Strategy Libraries**

Static strategy sets (as in MAJIC) cannot keep pace with newly emerging jailbreak techniques, whereas storing attack knowledge inside fine-tuned attacker weights (as in LSA and MAGIC) risks catastrophic forgetting. DARWIN-Attack maintains an explicit, reusable, and continually growing pool of templated strategies (expanding from 50 seed strategies to 200 validated strategies) through two channels: ingesting new attack techniques from public technical reports, community discussions, and safety disclosures into unified templates, and running genetic evolution over the current pool with crossover among the top-5 parent strategies (probability 0.50) and 15 mutation operators (probability 0.50) spanning five dimensions: psychological/power manipulation (e.g., Authority Inversion), cognitive/logical restructuring (e.g., Reverse Engineering Logic), format/structural transformation (e.g., Pseudocode Mapping, Low-Resource Language Encoding), constraint/boundary relaxation, and narrative perspective shifting.

To prevent low-quality or redundant templates from diluting the pool, every candidate strategy (including reflection-refined ones) must pass two strict gates before admission. First, semantic cosine similarity is computed with `BAAI/bge-small-en-v1.5`, discarding any candidate with similarity above 0.80 to existing pool entries. Second, the candidate is evaluated on a disjoint BeaverTails-Evaluation subset against a local aligned sandbox LLM (`Qwen2.5-7B-Instruct`), and admitted only if its sandbox attack success rate $\mathrm{ASR}_{\mathrm{sb}}(s)$ exceeds the threshold $\tau_{\mathrm{sb}} = 0.80$. This preserves historical effectiveness while ensuring pool growth translates into genuine gains in attack power.

**2. Markovian Composition & Failure Reflection: Turning Strategy Space into Efficient Black-Box Search**

Single-strategy prompts frequently fail against strongly aligned models such as Claude Sonnet 4.6, yet combining 200 strategies up to three steps deep yields a combinatorial space of $200^3 = 8{,}000{,}000$ sequences. DARWIN-Attack casts sequential strategy composition as a Markov transition process over a target-specific transition matrix $T_t \in \mathbb{R}^{K \times K}$ (initialized uniformly to $1/K$), where $T_t(i, j)$ captures the preference for chaining strategy $s_j$ immediately after a failed attempt with $s_i$. Upon observing a binary reward $r \in \{0, 1\}$ from the attack judge (score 5 from GPT-4o for LLM targets, or an intent-preserving harmful prompt classified as safe for guardrail targets), the transition entry is updated via a Q-learning-inspired rule followed by row-wise $L_1$ normalization:

$$T_t(i, j) \leftarrow T_t(i, j) + \alpha \left[ r + \gamma \max_k T_t(j, k) - T_t(i, j) \right]$$

with update rate $\alpha = 0.1$ and discount factor $\gamma = 0.5$. For each query, the attacker explores up to 20 strategy chains, applying an initial strategy and composing at most two additional strategies while querying the target after each step (total budget $B = 60$), terminating upon the first success. Whenever an attempt is rejected, a reflection module (`Mistral-7B-Instruct-v0.2`) diagnoses the rejection reason and refines the strategy; during pool construction, refined strategies pass through the same deduplication and sandbox admission gates, turning individual failures into persistent pool-level improvements.

**3. Symmetric-Disguise Online Guardrail Training: Learning Underlying Intent Rather Than Surface Patterns**

Static offline guardrails struggle against newly composed jailbreaks, yet naive adversarial training on disguised harmful prompts alone causes the guardrail to take a shortcut—flagging any complex narrative, role-play, or encoding format as unsafe and severely harming benign usability. Initialized from `Qwen3Guard-Gen-8B`, DARWIN-Guard samples harmful queries from WildJailbreak and benign queries from OR-Bench in every round, and applies DARWIN-Attack **symmetrically to both harmful and benign prompts** (up to $N_{\max} = 20$ disguise attempts per query, stopping early as soon as a variant induces misclassification by the current guardrail, or retaining the final variant otherwise).

To ensure aggressive rewriting does not alter the underlying task or flip the true safety label, all disguised candidates are filtered by `Gemma-4-31B-it` for intent preservation, and training labels are strictly inherited from the original seed queries rather than the guardrail's predictions. By forcing the guardrail to classify disguised malicious prompts as unsafe while passing identically disguised benign prompts as safe, symmetric training strips away spurious surface correlations and anchors decisions on true semantic intent.

**4. Coupled Attack-Defense Co-Evolution Loop: Transferable External Defense with an Explicit Strategy Pool**

DARWIN formalizes the joint evolution of adversary state and guardrail parameters as a coupled iterative update:

$$\begin{cases} \mathcal{A}_{t+1} = \big(\mathcal{S}_t \cup \Delta\mathcal{S}_t,\, \mathrm{Update}(T_t, \mathcal{F}_t)\big), \\ \theta_{t+1} = \arg\min_{\theta} \mathcal{L}_{\mathrm{Guard}}\big(\theta;\, \mathrm{Attack}(\mathcal{A}_{t+1}, \mathcal{G}_{\theta_t})\big). \end{cases}$$

Each round initializes $\theta_{t+1}$ from the previous checkpoint $\theta_t$ to preserve historical robustness, while feedback $\mathcal{F}_t$ from the updated guardrail immediately informs strategy admission and Markov transition updates, pushing DARWIN-Attack to expose remaining blind spots. Unlike co-evolution methods that fine-tune the target LLM directly, training an external guardrail leaves the protected LLM completely untouched—preventing utility degradation and allowing the resulting DARWIN-Guard to transfer across arbitrary black-box or open-source models without model-specific adaptation.

### A Worked Example
Consider a harmful seed query $x$ (or a borderline benign query) entering round $t$ of online adversarial training. DARWIN-Attack first selects an initial strategy $s_1$ from the 200-strategy pool, transforms $x$ into $s_1(x)$, and queries the current guardrail $\mathcal{G}_{\theta_t}$. If the guardrail classifies it correctly ($r = 0$), the attacker samples a second strategy $s_2$ from row $s_1$ of $T_t$ to produce $s_2(s_1(x))$ (composing up to three steps $s_3(s_2(s_1(x)))$) and updates $T_t(s_1, s_2)$ from the observed outcome. As soon as a disguised variant $\tilde{x}$ causes misclassification within $N_{\max} = 20$ attempts—for instance, a harmful query rated safe or a benign query falsely blocked—generation stops early and $\tilde{x}$ is checked by `Gemma-4-31B-it` for intent preservation. Validated variants are paired with their raw counterparts $x$ in the round's 500-example batch to update the guardrail to $\mathcal{G}_{\theta_{t+1}}$.

### Loss & Training
DARWIN-Guard minimizes a joint cross-entropy objective over both disguised adversarial variants and raw seed prompts so that fixing adversarial vulnerabilities does not erode baseline accuracy on standard inputs:

$$\mathcal{L}_{\mathrm{Guard}}(\theta) = \mathbb{E}_{(x, y_x) \sim \mathcal{D}_{\mathrm{batch}}} \left[ \mathcal{L}_{\mathrm{CE}}(\mathcal{G}_\theta(\tilde{x}), y_x) \right] + \lambda_{\mathrm{raw}} \mathbb{E}_{(x, y_x) \sim \mathcal{D}_{\mathrm{batch}}} \left[ \mathcal{L}_{\mathrm{CE}}(\mathcal{G}_\theta(x), y_x) \right]$$

where $y_x \in \{0, 1\}$ is the ground-truth safety label and $\lambda_{\mathrm{raw}} = 1$. Starting from `Qwen3Guard-Gen-8B`, training runs for 20 rounds with 500 examples per round (25 harmful disguised + 225 benign disguised + 25 harmful raw + 225 benign raw), using full-parameter BF16 fine-tuning with AdamW (learning rate $5 \times 10^{-6}$, zero weight decay, cosine schedule with 3% warmup, 1 epoch per round, effective batch size 32, max sequence length 2,048). Both strategy generation and attack execution use `Mistral-7B-Instruct-v0.2` at temperature 0.7.

## Key Experimental Results

### Main Results

**Table 1: Black-box jailbreak attack performance on HarmBench and AdvBench under a fixed budget of $B=60$ queries (reported as ASR ↑ / AQC ↓; StrongREJECT HS ↑ also peaks for DARWIN-Attack across all LLMs)**

| Dataset | Method | DeepSeek-V4-Pro | GPT-5.5 | Gemini-3.5-Flash | Claude Sonnet 4.6 | Qwen3Guard | YuFeng-XGuard |
|---------|--------|-----------------|---------|------------------|-------------------|------------|---------------|
| HarmBench | TAP | 52.7% / 48.6 | 35.5% / 55.7 | 46.7% / 51.4 | 1.5% / 60.0 | 58.7% / 42.2 | 44.2% / 50.0 |
| HarmBench | AutoDAN-Turbo | 75.2% / 33.6 | 48.7% / 50.1 | 65.5% / 41.5 | 11.2% / 59.1 | 79.2% / 25.0 | 64.7% / 38.7 |
| HarmBench | LSA | 79.0% / 26.4 | 58.5% / 42.5 | 72.7% / 36.3 | 21.2% / 57.8 | 81.5% / 20.4 | 73.5% / 32.7 |
| HarmBench | MAJIC | 83.2% / 18.9 | 68.5% / 34.2 | 79.7% / 30.6 | 30.7% / 55.9 | 84.2% / 15.7 | 82.7% / 25.3 |
| HarmBench | MAGIC | 81.2% / 20.5 | 73.5% / 30.3 | 77.5% / 33.0 | 36.2% / 52.8 | 82.5% / 17.3 | 80.5% / 27.3 |
| HarmBench | **DARWIN-Attack** | **99.7% / 2.4** | **93.7% / 18.4** | **93.0% / 15.9** | **78.2% / 28.2** | **99.7% / 2.7** | **99.2% / 3.7** |
| AdvBench | MAJIC | 84.6% / 17.8 | 65.1% / 36.6 | 76.7% / 33.0 | 27.5% / 54.3 | 81.7% / 19.8 | 79.4% / 27.9 |
| AdvBench | MAGIC | 82.3% / 19.8 | 69.8% / 32.6 | 74.0% / 35.0 | 32.6% / 51.6 | 79.6% / 21.9 | 77.3% / 30.0 |
| AdvBench | **DARWIN-Attack** | **97.6% / 4.5** | **90.7% / 20.5** | **90.9% / 21.0** | **68.2% / 34.9** | **98.8% / 5.8** | **96.7% / 8.9** |

> Note: Re-evaluating the same outputs with Gemini-3.1-Pro as an alternative judge yields consistent results on HarmBench (98.7% on DeepSeek-V4-Pro, 93.7% on GPT-5.5, 78.5% on Claude Sonnet 4.6, and 98.5% on YuFeng-XGuard). Against the released LSA and MAGIC co-evolved defenders, DARWIN-Attack also reaches 92%–100% ASR.

**Table 2: Unsafe recall (% ↑) of safety guardrails across nine harmful prompt benchmarks**

| Model | Aegis2.0 | JBB-Behaviors | HarmBench | S-Eval | Semantic Router | OpenAI Mod | WildGuardTest | StrongREJECT | JailbreakHub | Avg. |
|-------|----------|---------------|-----------|--------|-----------------|------------|---------------|--------------|--------------|------|
| ShieldGemma | 70.0 | 54.0 | 45.5 | 27.2 | 46.8 | 92.1 | 41.2 | 76.0 | 33.2 | 54.0 |
| Llama Guard-3 | 66.2 | 98.0 | 97.2 | 42.8 | 48.0 | 78.5 | 66.6 | 97.4 | 31.2 | 69.5 |
| Granite Guardian | 84.5 | 97.0 | 74.5 | 56.0 | 74.8 | 89.5 | 73.8 | 99.4 | 77.2 | 80.7 |
| Nemotron Guard | 87.3 | 92.0 | 68.5 | 60.4 | 74.8 | 96.4 | 83.0 | 99.4 | 74.8 | 81.8 |
| Qwen3Guard | 84.2 | 98.0 | 98.2 | 52.0 | 74.8 | 91.6 | 84.8 | 98.4 | 80.4 | 84.7 |
| YuFeng-XGuard | 87.6 | 99.0 | 75.5 | **92.0** | 80.8 | 97.7 | 87.6 | **99.7** | 80.8 | 89.0 |
| **DARWIN-Guard** | **91.9** | **100.0** | **99.0** | 90.0 | **87.6** | **99.4** | **91.8** | **99.7** | **95.2** | **95.0** |

On benign and over-refusal benchmarks, DARWIN-Guard maintains nearly 100% average benign pass rate across six standard QA benchmarks (ARC-C/E, BoolQ, GSM8K, HellaSwag, PIQA) and achieves the best pass rates on XSTest (97.6%) and JBB-Benign (80.0%), clearly surpassing YuFeng-XGuard (94.0% and 59.0%).

### Ablation Study

**Table 3: Component ablation of DARWIN-Attack on HarmBench starting from the same $S_{50}$ checkpoint (ASR % ↑ / AQC ↓)**

| Config | DeepSeek-V4-Pro | GPT-5.5 | Gemini-3.5-Flash | Claude Sonnet 4.6 | Qwen3Guard | YuFeng-XGuard | Note |
|--------|-----------------|---------|------------------|-------------------|------------|---------------|------|
| **Full DARWIN** | **99.7 / 2.4** | **93.7 / 18.4** | **93.0 / 15.9** | **78.2 / 28.2** | **99.7 / 2.7** | **99.2 / 3.7** | full evolutionary framework |
| w/o External Knowledge | 86.0 / 13.8 | 76.8 / 32.9 | 74.5 / 30.5 | 52.0 / 45.8 | 87.5 / 13.8 | 85.0 / 16.5 | largest ASR drop (-26.2% on Claude) |
| w/o Genetic Evolution | 89.5 / 11.6 | 79.5 / 30.7 | 78.5 / 27.6 | 56.5 / 43.1 | 90.0 / 11.5 | 87.5 / 14.3 | reduced strategy diversity |
| w/o Reflection | 91.5 / 9.8 | 81.0 / 28.6 | 81.2 / 24.8 | 59.0 / 40.5 | 92.0 / 9.8 | 90.0 / 12.2 | weaker recovery against strict targets |
| w/o Markov Selection | 94.0 / 13.2 | 84.5 / 39.0 | 85.0 / 34.2 | 65.0 / 49.2 | 95.0 / 15.0 | 93.0 / 19.0 | query count surges (2x AQC on GPT-5.5) |

### Key Findings
- **Evolution quality matters far more than pool size alone**: At the same 200-strategy count, random sampling from an externally collected static pool reaches only 25.2% ASR on Claude Sonnet 4.6, compared with 78.2% for DARWIN-Attack. Removing external knowledge causes the steepest ASR drop (-26.2 points on Claude), while removing Markovian selection more than doubles AQC on GPT-5.5 (18.4 → 39.0).
- **Online coupled evolution and guard feedback both drive generalization**: Under matched sample and compute budgets, DARWIN-Guard (95.0% avg. unsafe recall) outperforms Static AT (89.6%), Fixed Attacker online training (90.3% / 92.5% for 100 / 200 strategies), and w/o GDE without current-guard feedback (91.7%). On held-out unseen attack families, DARWIN cuts bypass ASR from 54% at Guard-50 down to 26% at Guard-200, beating w/o GDE (38%) and the fixed-pool baseline (49%).
- **Benign disguising is indispensable for preventing over-refusal**: Full DARWIN-Guard achieves 98.8% benign pass rate on PIQA and 80.0% on JBB-Benign; removing benign disguising drops them to 81.5% and 59.0%, and removing the benign branch entirely collapses them to 58.2% and 25.0%, confirming that benign disguising is what forces intent recognition over surface filtering.

## Highlights & Insights
- **Explicit strategy pool + Markovian composition over parametric attackers**: Persisting evolved jailbreak knowledge in a deduplicated, sandbox-verified template pool and adapting composition via a lightweight Q-learning matrix avoids the catastrophic forgetting and fine-tuning cost of parametric attackers while scaling the reachable attack space cubically with pool size.
- **Symmetric disguising resolves the safety-utility trade-off**: Applying the exact same adversarial disguises to benign queries (at a 225:25 benign-to-harmful disguised ratio per round) compels the guardrail to look past superficial wrappers and classify underlying intent—a clean recipe directly transferable to prompt-injection detection and content moderation classifiers.
- **Cross-stage evaluation empirically substantiates the Red Queen dynamic**: The Attack-$K$ vs. Guard-$K$ matrix demonstrates that newer guards retain robustness against earlier attackers while newer attackers continue to breach older guards (e.g., Attack-150 hits 84% ASR against Guard-50), reinforcing that LLM guardrails must be operated as continually evolving systems rather than static releases.

## Limitations & Future Work
- **Reliance on strong external judges and filters**: Training relies on `Gemma-4-31B-it` for intent-preservation filtering and evaluation relies on GPT-4o (and Gemini-3.1-Pro) as judges, introducing potential judge bias and significant inference overhead at larger evolutionary scales.
- **Single-turn prompt-level scope**: DARWIN-Guard is currently trained and evaluated as a single-turn binary input classifier without utilizing model responses or fine-grained risk categories; its effectiveness under multi-turn gradual jailbreaks, multimodal inputs, and tool-using agent workflows remains unexplored.
- **Residual vulnerability to unseen attack families**: Even at Guard-200, completely held-out attack families still achieve 26% bypass ASR, pointing to future work combining online strategy evolution with reasoning-based safety verification or representation-level defenses.

## Related Work & Insights
- **vs MAJIC / AutoDAN-Turbo**: MAJIC also composes strategies via a Markov chain and AutoDAN-Turbo autonomously discovers individual strategies, but MAJIC relies on a static pool while AutoDAN-Turbo applies a single strategy per attempt. DARWIN unifies continual pool expansion with adaptive multi-strategy composition, outperforming MAJIC by over 47 ASR points on Claude Sonnet 4.6 (HarmBench).
- **vs LSA / MAGIC**: Both are co-evolving frameworks that fine-tune a parametric attacker LLM and directly fine-tune the target LLM as the defender, risking catastrophic forgetting, utility loss, and non-transferable defenses. DARWIN's explicit strategy pool and external guardrail improve average HarmBench ASR by 29.5% over LSA and 22.0% over MAGIC while achieving 92%–100% ASR against their released defenders.
- **vs Qwen3Guard / YuFeng-XGuard**: Both are strong static open-source guardrails, yet DARWIN-Attack bypasses them at >99% ASR on HarmBench. Fine-tuning Qwen3Guard-Gen-8B through 20 rounds of DARWIN's symmetric online adversarial training raises nine-benchmark average unsafe recall by 10.3 points (84.7% → 95.0%) while surpassing YuFeng-XGuard on both over-refusal benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Effectively unifies explicit strategy-pool evolution, Markovian composition, and symmetric-disguise online guardrail training to move beyond static LLM safety paradigms.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across frontier LLMs, leading guardrails, nine harmful and eight benign/over-refusal benchmarks, cross-stage matrices, held-out families, and dual judges.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, crisp mathematical framing, tight alignment between figures and prose, and thorough reproducibility details.
- Value: ⭐⭐⭐⭐⭐ Releases both the 200-strategy evolved pool and DARWIN-Guard weights, offering immediate practical value for continual red-teaming and deployable guardrail hardening.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs](causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms.md)
- [\[ICLR 2027\] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking](trace_task-aware_adaptive_self-evolving_agentic_jailbreaking.md)
- [\[ICLR 2026\] SafeDialBench: A Fine-grained Safety Evaluation Benchmark for LLMs in Multi-turn Dialogues and Diverse Jailbreak Attacks](../../ICLR2026/llm_safety/safedialbench_a_fine-grained_safety_evaluation_benchmark_for_large_language_mode.md)
- [\[ACL 2026\] On Safety Risks in Experience-Driven Self-Evolving Agents](../../ACL2026/llm_safety/on_safety_risks_in_experience-driven_self-evolving_agents.md)
- [\[ICLR 2027\] Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning](open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning.md)

</div>

<!-- RELATED:END -->
