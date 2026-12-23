---
title: >-
  [Paper Note] Length-Independent State Tracking Under a Parallel Scan
description: >-
  [ICLR 2027][LLM Efficiency][State Tracking] Proves affine parallel-scan RNNs realize at most definite automata at finite precision and introduces NFSM, a nonaffine table-composing recurrence achieving certified length-independent state tracking under an O(log L) parallel scan.
tags:
  - ICLR 2027
  - LLM Efficiency
  - State Tracking
  - Parallel Scan
  - Finite Precision
  - Neural Finite-State Machine
date: 2026-12-19
content_hash: 6e5e6a7f617c6591
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/) for clean math rendering, diagrams, and cross-venue search.

# Length-Independent State Tracking Under a Parallel Scan

**Conference**: ICLR 2027  
**arXiv**: [2609.32447](https://arxiv.org/abs/2609.32447)  
**OpenReview**: [https://openreview.net/forum?id=U4SXtm1SBf](https://openreview.net/forum?id=U4SXtm1SBf)  
**Code**: [https://julienbrandoit.github.io/length-independent-state-tracking/](https://julienbrandoit.github.io/length-independent-state-tracking/)  
**Area**: LLM Efficiency  
**Keywords**: state tracking, parallel scan, finite precision, Neural Finite-State Machine, linear RNN  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/](https://en.papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/)  

## TL;DR
This paper proves that under finite-precision perturbations, affine recurrences (SSMs, linear attention, gated linear RNNs) can realize at most definite automata with length independence, and introduces the Neural Finite-State Machine (NFSM), a nonaffine parallel-scan recurrence over discrete transition tables that achieves certified zero-error tracking across algebraic groups, monoids, and textual benchmarks.

## Background & Motivation
State tracking requires maintaining and sequentially updating an internal memory variable as inputs arrive, underpinning coreference resolution, code execution tracing, and belief maintenance in partially observable environments. Modern efficient sequence models—including State Space Models (SSMs) such as Mamba, linear attention variants such as DeltaNet, and gated linear RNNs such as minGRU—avoid the $O(L)$ sequential depth of classic RNNs by restricting hidden-state updates to affine recurrences $h_t = A_{x_t} h_{t-1} + b_{x_t}$, which can be evaluated in $O(\log L)$ depth via parallel scans. Prior expressivity studies under exact or log-precision arithmetic have shown that enriching affine transitions with negative eigenvalues, unitary matrices, generalized Householder products, or column one-hot dictionaries (e.g., Mamba-, AUSSM, PD-SSM) theoretically unlocks full finite-state tracking.

In practice, however, gradient-trained affine models operate at finite precision and routinely collapse toward chance not far beyond their training horizon. This paper isolates the part of that failure that no amount of training can cure: floating-point rounding and the reassociation performed by the parallel scan itself inject a bounded perturbation $\eta > 0$ at every step. Staying correct at every sequence length under fixed precision (length independence) demands two competing geometric dynamics within a single step—local contraction inside each state cell to erase numerical drift, paired with global separation to keep distinct state cells apart. Because an affine recurrence applies a single linear rate $A_w$ uniformly across the hidden space, $\rho(A_w) \ge 1$ lets perturbations accumulate unchecked, whereas $\rho(A_w) < 1$ contracts both errors and state separations alike, restricting any affine stack of arbitrary width or depth to definite automata that depend only on a bounded input suffix.

Rather than viewing parallel-scan compatibility as a mandate for affine updates, the authors reframe it as a representation budget on composite maps: a recurrence is scannable whenever its composed maps admit a bounded bit representation and an inexpensive associative merge. Applying a restoring nonlinearity directly to the previous hidden state creates multistable attractors on which every input symbol acts as a discrete transition table. **Core idea: introduce the Neural Finite-State Machine (NFSM), which pairs an input-generated logit matrix with a hidden-state `argmax` restoration operator to learn discrete transition tables directly, enabling bit-exact $O(\log L)$ parallel scans via integer gathers while annihilating numerical perturbations at every step.**

## Method

### Overall Architecture
The paper first derives necessary and sufficient step-level geometric conditions for length-independent finite-state tracking at finite precision, then constructs the nonaffine NFSM block to satisfy both those conditions and a compact scan budget. Inside an NFSM layer, encoded token representations feed $r$ parallel heads; each head maps the current input to a $d_i \times d_i$ logit matrix, extracts a discrete transition table via column-wise `argmax`, and merges the sequence of tables with an $O(\log L)$-depth parallel scan of exact integer gathers before reading out a learned value vector per attractor index. For tasks with coupled state factors, multiple NFSM layers are stacked with width-2 causal convolutions between layers so upper-layer transition tables can condition on both the current and previous attractor outputs of lower layers, forming a Krohn-Rhodes-style cascade.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sequence & Encoding<br/>(token embedding + backbone)"] --> B["Exact-Restoring Single-Head Update<br/>input logit matrix θ_x → column argmax table σ_x"]
    B --> C["Parallel Scan over Transition Tables<br/>O(log L)-depth exact gather merge σ_y ∘ σ_x"]
    C --> D["Multi-Head Direct Products & Layer Cascades<br/>parallel state channels / stacked dependent layers"]
    D --> E["Straight-Through Gumbel-Softmax Training<br/>integer-index forward + reverse adjoint scan"]
    E --> F["State Predictions &<br/>Certified Extracted Tables"]
```

### Key Designs

**1. Dual-Rate Finite-Precision Theory and Exact-Restoring Single-Head Update: Erasing Drift While Preserving State Separation**

Under per-step perturbations bounded by $\eta$, length-independent realization is equivalent to partitioning a bounded decodable region $U = \bigsqcup_{q \in Q} U_q$ such that $\Phi_x(U_q) \oplus \bar{B}_\eta \subseteq U_{\delta_x(q)}$ for every state $q$ and symbol $x$. Iterated over words, this forces every composite map to contract each cell's diameter by at least $2\eta$ while keeping cells heading to distinct states at least $2\eta$ apart. Since an affine map governs both signal differences and perturbations with the same operator $A_w$, it has zero robust capacity beyond a bounded suffix at any width or depth, even with arbitrary nonlinearities between layers.

To achieve both rates in one step, an NFSM head maintains $d$ discrete attractors at the standard basis vectors $\mathbf{1}_1, \dots, \mathbf{1}_d \in \mathbb{R}^d$. Given an input-dependent logit matrix $\theta_x \in \mathbb{R}^{d \times d}$, the head executes a nonaffine update combining execution and restoration:

$$\Phi_x(h) = \mathrm{rd}\bigl(\theta_x \, \mathrm{rd}(h)\bigr), \qquad \mathrm{rd}(h) \coloneq \mathbf{1}_{\arg\max_j \mathbf{1}_j^{\mathsf{T}} h}$$

The inner $\mathrm{rd}$ snaps any perturbed previous hidden state back to its basin's basis vector $\mathbf{1}_k$, multiplication by $\theta_x$ selects column $k$ as transition scores, and the outer $\mathrm{rd}$ restores the state onto $\mathbf{1}_{\sigma_x(k)}$ where $\sigma_x(k) = \arg\max_j (\theta_x)_{jk}$. Each basin collapses to a single code point in one step (exact restoration, contraction rate zero) while distinct basis vectors remain separated by a fixed margin; as long as numerical perturbations to $\theta_x$ stay below half the smallest column logit margin, the executed transition table is invariant at every sequence length.

**2. Parallel Scan over Transition Tables: Replacing Affinity with a Bounded Representation Budget**

Parallel scans do not require affine dynamics; they only require an injective $b$-bit representation of the transition monoid $M_\Phi$ and a $c$-operation associative composition rule. Moreover, because floating-point arithmetic is nonassociative, parallelizing an affine recurrence across a scan tree actively injects rounding discrepancies relative to sequential execution—turning the scan itself into a perturbation source.

Each NFSM head represents a symbol's action directly as an element $\sigma_x \in T_d$ of the full transformation monoid on $d$ attractor indices. Storing a table costs $b = d\lceil\log_2 d\rceil$ bits (within a $1 + o(1)$ factor of the information-theoretic minimum $\lceil d \log_2 d \rceil$), and composing two tables $(\sigma_y \circ \sigma_x)(k) = \sigma_y(\sigma_x(k))$ is simply $d$ integer gathers in $O(d)$ operations. Because all per-token tables are computed in parallel from the inputs and integer gathers are strictly associative, the $O(\log L)$-depth parallel scan produces trajectories that are bit-identical to sequential evaluation.

**3. Multi-Head Direct Products and Layer Cascades: Scaling State Capacity Without Quadratic Blowup**

Encoding large automata inside a single head (such as the 7,920-element Mathieu group $M_{11}$) would require prohibitive $d^2$ logit matrices. NFSM factors large state spaces in two complementary ways. Within a layer, $r$ independent heads of sizes $d_1, \dots, d_r$ act as parallel memory channels whose joint index lies in $\prod_i \{1, \dots, d_i\}$, reducing the logit count from $(\prod_i d_i)^2$ to $\sum_i d_i^2$. For example, the symmetric group $S_n$ of size $n!$ can be tracked by $n-1$ heads of size $n$ recording the image of each point.

When state components depend asymmetrically on one another (as in textual tracking where a sentence's first person determines which item holders swap next), NFSM stacks $s$ layers in cascade. After lower layers complete their scans, their attractor value vectors pass through a width-2 causal convolution (preserving previous-step context when noninjective resets occur) to parameterize upper-layer logits. Scanning layers sequentially yields total parallel depth $O(s \log L)$ while matching the expressive reach of Krohn-Rhodes cascades.

**4. Straight-Through Gumbel-Softmax Training and Exact Table Certification**

Because `argmax` has zero gradient almost everywhere, training uses a straight-through Gumbel-Softmax estimator: during the forward pass, temperature-scaled logits $\theta_{x_t}/\nu$ are perturbed with independent Gumbel noise before taking a hard column-wise `argmax`, keeping forward execution strictly on integer indices and exact scans. The backward pass differentiates through the equivalent column one-hot recurrence via a reverse parallel scan computing adjoints $\lambda_t(k) = \bar{g}_t(k) + \lambda_{t+1}(\sigma_{t+1}(k))$, applying the softmax Jacobian only to the column $k_{t-1}$ actually visited at step $t$.

At test time, removing Gumbel noise allows every symbol's exact transition table $\sigma_x$ to be read directly from the logits for any finite alphabet. By exhaustively traversing all reachable joint indices from the initial state and verifying readout agreement on every transition, length independence is formally certified for all sequence lengths rather than merely inferred from finite-length sampling.

### Loss & Training
All models share a 128-width backbone trained with AdamW (learning rate $10^{-3}$ cosine-decayed to $10^{-4}$, weight decay $10^{-4}$, gradient clip norm 1.0), using batch size 256 and length 64 on algebraic tasks and batch size 64 and length 256 on TSO, with NFSM temperature $\nu = 0.5$. To prevent gradients from chasing downstream errors caused by an earlier wrong state, per-position cross-entropy after the first error position $t^\star$ is exponentially down-weighted by $e^{-\lambda(t - t^\star)}$ ($\lambda = 3$). For NFSM, an exploration penalty $\mathcal{E}^{(b)}$ at $t^\star$ regularizes the column logit standard deviation when it exceeds the Gumbel noise standard deviation $\sigma_G = \pi/\sqrt{6}$ so wrong entries remain revisitable:

$$\mathcal{L} = \frac{1}{B} \sum_{b=1}^{B} \left[ \frac{\sum_t w_t^{(b)} \mathrm{CE}(q_t^{(b)})}{\sum_t w_t^{(b)}} + \mathrm{CE}(a^{(b)}) + \beta_s \mathcal{E}^{(b)} \right], \qquad w_t^{(b)} = e^{-\lambda(t - t^\star)_+} \kappa_{q_t^{(b)}}$$

where $\kappa_q$ is a class-balancing weight, $\mathrm{CE}(a^{(b)})$ supervises the final answer on TSO only, and $\beta_s$ cosine-decays from 0.03 to 0.003. Baselines use the same objective without $\mathcal{E}^{(b)}$.

## Key Experimental Results

### Main Results
A 1-layer (algebraic tasks) or 2-layer (TSO) NFSM is compared against three 4-layer, width-256 affine baselines spanning both branches of Theorem 4.1: Mamba- (contracting, $\rho < 1$), AUSSM (isometric, $\rho = 1$), and PD-SSM (input-side hardmax over a matrix dictionary, but still affine and contracting in $h_{t-1}$). The table reports the median failing length $L_{\max}$ over 5 seeds (defined as accuracy dropping below 90% for baselines and below 100% for NFSM; `×` denotes 0/5 seeds learned the task; `†` denotes exact extracted-table isomorphism certifying all lengths).

| Task (Reachable States) | Category | NFSM (1/2L) | Mamba- (4L) | AUSSM (4L) | PD-SSM (4L) |
|---|---|---|---|---|---|
| $\mathbb{Z}_2$ (2) | Abelian group | $\ge 1\text{M}^\dagger$ (5/5) | 4352 (5/5) | 144 (5/5) | 110 (5/5) |
| $\mathbb{Z}_{16}$ (16) | Abelian group | $\ge 1\text{M}^\dagger$ (5/5) | 85 (4/5) | 135 (5/5) | 98 (5/5) |
| $S_3$ (6) | Nonabelian group | $\ge 1\text{M}^\dagger$ (5/5) | 186 (5/5) | 128 (5/5) | 133 (5/5) |
| $S_4$ (24) | Nonabelian group | $\ge 1\text{M}^\dagger$ (5/5) | 105 (4/5) | 89 (5/5) | 131 (5/5) |
| $A_5$ (60) | Nonsolvable simple group | $\ge 1\text{M}^\dagger$ (5/5) | $\times$ (0/5) | 82 (5/5) | 187 (5/5) |
| $M_{11}$ (7920) | Nonsolvable Mathieu group | $\ge 32\text{k}^\dagger$ (5/5) | $\times$ (0/5) | $\times$ (0/5) | $\times$ (0/5) |
| $\mathrm{DFF}_5$ (3) | Definite flip-flop (5-step) | $\ge 1\text{M}^\dagger$ (5/5) | $\ge 1\text{M}$ (5/5) | 96 (5/5) | $\ge 256\text{k}$ (5/5) |
| $\mathrm{FF}$ (3) | Nondefinite flip-flop | $\ge 1\text{M}^\dagger$ (5/5) | 178 (5/5) | 119 (5/5) | 133 (5/5) |
| $\mathrm{TSO}_3$ (44) | Textual object tracking | $\ge 1\text{M}$ (5/5) | 1501 (2/5) | $\times$ (0/5) | 363 (5/5) |
| $\mathrm{TSO}_4$ (202) | Textual object tracking | $\ge 1\text{M}$ (5/5) | $\times$ (0/5) | $\times$ (0/5) | 1922 (1/5) |
| $\mathrm{TSO}_5$ (1132) | Textual object tracking | $\ge 128\text{k}$ (5/5) | $\times$ (0/5) | $\times$ (0/5) | 321 (1/5) |

(Note: $\ge 32\text{k}$ and $\ge 128\text{k}$ reflect single-GPU memory limits rather than accuracy degradation.)

### Ablation Study
Exhaustive transition-table extraction and seed-to-seed failing-length dispersion (Appendix Tables 5 and 6) confirm both the zero-redundancy factorization of multi-head NFSMs and the high variance of affine extrapolation horizons:

| Task | NFSM Heads $(d_i)$ | Total Joint Indices $\prod d_i$ | Reached Indices / Task States | Certification | Best Affine Baseline Seed Range $[\min; \max]$ |
|---|---|---|---|---|---|
| $\mathbb{Z}_2$ | $(2)$ | 2 | 2 / 2 | 5/5 exact isomorphism | Mamba-: $[326; \ge 512\text{k}]$ |
| $S_3$ | $(3, 2)$ | 6 | 6 / 6 | 5/5 exact isomorphism | AUSSM: $[100; 216]$ |
| $S_4$ | $(4, 3, 2)$ | 24 | 24 / 24 | 5/5 exact isomorphism | PD-SSM: $[101; 171]$ |
| $A_5$ | $(5, 12)$ | 60 | 60 / 60 | 5/5 exact isomorphism | PD-SSM: $[141; 288]$ |
| $M_{11}$ | $(11, 11, 11, 11)$ | 14,641 | 7,920 / 7,920 | 5/5 exact isomorphism | No baseline converged |
| $\mathrm{FF}$ | $(3)$ | 3 | 3 / 3 | 5/5 exact isomorphism | Mamba-: $[143; 1738]$ |

### Key Findings
- **The definite boundary ($\mathrm{DFF}_5$ vs. $\mathrm{FF}$) directly confirms Theorem 4.1**: On $\mathrm{DFF}_5$ (where every 5-symbol suffix determines the state), the contracting baselines Mamba- and PD-SSM hold up to $\ge 1\text{M}$ and $\ge 256\text{k}$ steps, but both collapse at 178 and 133 steps on the nondefinite $\mathrm{FF}$; AUSSM ($\rho = 1$) fails around 100 steps on both because it cannot damp perturbations.
- **Hidden-state PCA visualizes both failure branches**: Driven by $(+1)^T$ on $\mathbb{Z}_5$, Mamba-'s five state clusters collapse onto a single point on a decision boundary within ~100 steps (loss of global separation), AUSSM's clusters drift and interleave across cells (loss of local contraction), while NFSM remains pinned to five exact attractor points across all time windows.
- **Multi-head factorization learns clean algebraic quotients and interpretable registers**: On $S_3$ with heads $(3, 2)$, one head learns the image of element 1 and the other learns permutation parity; on $M_{11}$, four 11-state heads visit exactly the 7,920 valid group elements out of 14,641 joint indices with zero redundancy. On 2-layer $\mathrm{TSO}_4$, second-layer heads individually track each item's holder while first-layer heads jointly act as a parser passing the active subject.
- **Practical parallel-scan runtime on A100**: Across training steps (forward + backward) at $d = 16$ from $L = 2^6$ to $2^{17}$, NFSM's parallel scan substantially outperforms sequential loops and is the fastest of all four models. At $L = 2^{12}$, NFSM remains fastest for $d \in [4, 64]$ and faster than PD-SSM across all tested widths up to $d = 256$, despite computing $d^2$ logits per step.

## Highlights & Insights
- **Reframing parallel-scan compatibility as a representation budget rather than affinity**: Breaking the assumption that scannable RNNs must be linear/affine unlocks nonaffine, exactly restoring dynamics whose integer table merges are strictly associative and immune to floating-point scan drift.
- **Exposing the "undeclared context window" of contracting linear RNNs**: Any language model built on contracting affine recurrences silently loses inputs older than a horizon governed by learned decay gates and arithmetic precision, without raising any overflow signal.
- **Replacing empirical extrapolation with formal verification**: Because NFSM commits to discrete table entries at every step, trained automata can be extracted directly from model weights and exhaustively verified, offering a transferable building block for neuro-symbolic interpretability and long-horizon POMDP control.

## Limitations & Future Work
- **Restricted to finite-state tracking**: The theoretical guarantees and table representation assume a fixed transformation monoid $T_n$; tasks requiring unbounded state growth such as non-modular counting or arbitrary-depth stack nesting remain outside the framework.
- **Pre-specified state capacity and memory-bandwidth bottlenecks**: Head counts and state sizes $d_i$ must be chosen up front, and the optimization trade-off of over-provisioning capacity is not yet characterized. Furthermore, the current $d^2$ logit parameterization is memory-bandwidth bound; custom fused kernels or low-rank logit dictionaries ($\theta_x = \sum_\ell (\omega_x)_\ell \Theta_\ell$) are promising optimizations left for future work.
- **Evaluation confined to synthetic and controlled textual tasks**: End-to-end integration into large-scale pretrained language models, continuous high-dimensional inputs (where exhaustive alphabet enumeration is infeasible), and long-episode reinforcement learning has yet to be tested.

## Related Work & Insights
- **vs. Mamba- / DeltaNet / AUSSM (Affine Parallel-Scan Architectures)**: These architectures enlarge exact-arithmetic transition monoids via negative eigenvalues, Householder reflections, or unitary rotations, but remain single-rate affine maps in $h_{t-1}$ and thus fall into either the $\rho < 1$ or $\rho = 1$ failure branch at finite precision; NFSM applies nonlinear `argmax` restoration directly to the hidden state to eliminate drift.
- **vs. PD-SSM (Terzic et al., 2025)**: PD-SSM also employs column one-hot transition matrices, but its hardmax operates solely on the input to select a matrix while multiplying $h_{t-1}$ by a contracting diagonal factor; without hidden-state restoration, it still fails beyond a few hundred steps on nondefinite tasks where single-layer NFSM succeeds at arbitrary length.
- **vs. DEER / ParaRNN (Parallel Newton Solvers for Nonlinear RNNs)**: These methods parallelize arbitrary nonlinear RNNs via Newton iterations, but solver tolerances add to per-step error $\eta$ and do not enforce multistable restoration; NFSM instead designs exact composable tables so parallel and sequential runs match bit for bit.
- **vs. Memory Recurrent Units (BMRU / CMRU)**: MRUs implicitly construct coordinate-wise flip-flop transition tables by assuming convergence to attractors between steps, but cannot realize even $\mathbb{Z}_2$ in a single layer; NFSM explicitly parameterizes the full transformation monoid $T_d$ and composes heads and layers to cover all finite automata.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the exact dual-rate geometric impossibility behind affine state-tracking collapse at finite precision and introduces a genuinely original nonaffine parallel-scan architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers abelian groups, nonsolvable groups up to $M_{11}$ (7,920 states), definite vs. nondefinite flip-flops, and textual TSO with formal table certification, PCA geometry, and A100 runtime benchmarks; only large-scale LLM pretraining remains untested.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, rigorous, and cohesive, bridging von Neumann's restoring organs, Krohn-Rhodes cascades, and modern parallel-scan RNN engineering with thorough proofs.
- Value: ⭐⭐⭐⭐⭐ Resolves a foundational puzzle in modern SSMs and linear attention while providing a practical, verifiable architectural primitive for durable long-horizon memory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Kalman Linear Attention: Parallel Bayesian Filtering For Efficient Language Modelling and State Tracking](../../ICML2026/llm_efficiency/kalman_linear_attention_parallel_bayesian_filtering_for_efficient_language_model.md)
- [\[ICLR 2027\] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2027\] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)
- [\[ICLR 2027\] History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)

</div>

<!-- RELATED:END -->
