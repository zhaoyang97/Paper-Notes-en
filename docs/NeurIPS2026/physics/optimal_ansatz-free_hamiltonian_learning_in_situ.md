---
title: >-
  [Paper Note] Optimal Ansatz-Free Hamiltonian Learning in Situ
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][Hamiltonian Learning] A control-free, ancilla-free ansatz-free Hamiltonian learning algorithm achieving the optimal SQL total evolution time via band-limited kernel sampling and displacement sieving.
tags:
  - NeurIPS 2026
  - "Physics & Scientific Computing"
  - Hamiltonian Learning
  - Quantum Metrology
  - Standard Quantum Limit
date: 2026-10-31
content_hash: 7d4f9c1b8a2e503a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/optimal_ansatz-free_hamiltonian_learning_in_situ/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/optimal_ansatz-free_hamiltonian_learning_in_situ/) for clean math rendering, diagrams, and cross-venue search.

# Optimal Ansatz-Free Hamiltonian Learning in Situ

**Conference**: NeurIPS 2026  
**arXiv**: [2606.19486](https://arxiv.org/abs/2606.19486)  
**OpenReview**: [https://openreview.net/forum?id=ZYCtg2pJYn](https://openreview.net/forum?id=ZYCtg2pJYn)  
**Area**: Physics & Scientific Computing  
**Keywords**: Hamiltonian Learning, Standard Quantum Limit, Ansatz-Free, In Situ Characterization, Band-Limited Kernel  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/optimal_ansatz-free_hamiltonian_learning_in_situ/](https://en.papernotes.org/NeurIPS2026/physics/optimal_ansatz-free_hamiltonian_learning_in_situ/)  

## TL;DR
Addressing the hardware bottleneck of lacking coherent control and ancillary qubits on near-term quantum platforms, this paper proposes the first control-free, ancilla-free ansatz-free Hamiltonian learning algorithm that uses only Pauli product state preparation and measurement, achieving the optimal SQL total evolution time $\Theta(\frac{\Lambda}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$.

## Background & Motivation
Accurately characterizing the Hamiltonian that governs a closed quantum system—known as Hamiltonian learning—serves as a cornerstone subroutine for quantum device calibration, high-precision quantum sensing, and fault-tolerant quantum error correction. As programmable analog simulators, noisy intermediate-scale quantum (NISQ) devices, and early fault-tolerant processors continue to mature, the demand for rigorous, scalable in situ characterization protocols has become increasingly urgent to validate engineered quantum dynamics. However, in realistic near- and intermediate-term experimental setups, native dynamics cannot be paused arbitrarily, coherent quantum control gates cannot be interleaved during evolution, and preparing high-fidelity ancillary entangled states introduces substantial experimental and calibration overhead.

Existing ansatz-free Hamiltonian learning protocols have removed the reliance on prior knowledge of interaction topologies and achieved Heisenberg-limited scaling (total evolution time $\tilde{O}(M/\varepsilon)$), but they heavily rely on engineered time-reversal operations, ancillary entanglements, or ultra-short probe durations proportional to the target precision ($\Delta t \sim \varepsilon$). In the control-free, ancilla-free in situ regime where only product state preparation and product measurement are accessible, prior ansatz-free protocols suffer from total evolution time scaling as steep as $O(1/\varepsilon^4)$ without ancilla or $O(1/\varepsilon^3)$ with ancilla. This leaves a significant theoretical and practical gap from the fundamental standard quantum limit (SQL) lower bound of $\Omega(1/\varepsilon^2)$ known in quantum metrology.

The core tension lies in the fact that the unknown interactions of an ansatz-free Hamiltonian can be scattered arbitrarily across the exponentially large $4^n$ Pauli space. Without coherent control or ancillary interference to amplify signals, locating the non-zero support and estimating individual signed coefficients in polynomial time using only passive forward evolution and product readouts appeared prohibitively costly. This work breaks away from fine-grained finite-difference schemes by leveraging the natural frequency band-limited property of bounded-norm Hamiltonians. **Core idea: construct a randomized time-sampling framework based on smooth band-limited derivative kernels, which first captures all candidate interactions using a bit-flip displacement sieve in $O(\Lambda/\varepsilon^2)$ time, and then estimates all candidate signed coefficients in parallel via classical reweighting of cross-Pauli product measurements in an optimal total evolution time of $\Theta(\frac{\Lambda}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$.**

## Method

### Overall Architecture
The objective is to learn an unknown $n$-qubit Hamiltonian $H = \sum_{u \in S} \lambda_u P_u$ with bounded operator norm $\|H\| \leq \Lambda$. Operating strictly under the control-free, ancilla-free model with Pauli product state preparation, forward evolution $U(t) = e^{-iHt}$, and single-qubit Pauli product measurement, the pipeline consists of three sequential stages:
1. **Band-Limited Time Sampling and Displacement Sieve (Same-Pauli Measurements)**: Exploits the band-limited property of the auto-correlation function to construct a smooth second-order derivative kernel, evolves uniform random product eigenstates in $Z$ and $X$ bases, records bit-flip displacements, and constructs a candidate Pauli set $\widehat{\mathcal{U}}_{\mathrm{proj}}$ via Cartesian product of identified heavy projections;
2. **Cross-Pauli Parity Measurement and Global Unbiased Reweighting (Cross-Pauli Measurements)**: Evaluates the first-order derivative of cross-correlation functions using odd-intersection parity observables and a first-order derivative kernel, sharing a single set of measurement readouts to concurrently compute unbiased estimates for all visible candidate coefficients via classical probability reweighting;
3. **Discrete Grid Adaptation and SPAM Calibration**: Adapts continuous sampling to a realistic physical grid with minimal step size $t_0 < \frac{\pi}{6\Lambda}$, and incorporates local depolarizing noise calibration factors, preserving the same asymptotic evolution time without requiring ultra-fast pulse control.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Ansatz-free Hamiltonian evolution U(t)<br/>Bounded norm ‖H‖≤Λ, target precision ε"] --> D1["Band-Limited Time Sampling & Displacement Sieve<br/>Z/X same-basis evolution, bit-flip candidate set U_proj"]
    D1 --> D2["Cross-Pauli Parity Measurement & Unbiased Reweighting<br/>Shared measurement readouts, parallel coefficient estimation"]
    D2 --> D3["Discrete Grid Adaptation & SPAM Noise Calibration<br/>Grid t0<π/(6Λ), eliminating short-time pulse & noise bias"]
    D3 --> Out["Output: Reconstructed Hamiltonian H_ε<br/>Recovers all |λ_u|≥ε terms, total time Θ(Λ/ε² log(Λ/ε))"]
```

### Key Designs

**1. Band-Limited Time Sampling and Displacement Sieve: Pinpointing Support Projections in $O(\Lambda/\varepsilon^2)$ Evolution Time**
Directly probing every possible Pauli coefficient in an exponentially large space would require at least $1/\varepsilon^4$ samples. To circumvent this, the algorithm inspects the same-Pauli auto-correlation function $C_P(t) = 2^{-n}\mathrm{Tr}(e^{iHt} P e^{-iHt} P)$. Because all eigenvalues of $H$ lie in $[-\Lambda, \Lambda]$, the Fourier spectrum of $C_P(t)$ is strictly band-limited to $[-2\Lambda, 2\Lambda]$. Its first derivative vanishes at $t=0$, while its second derivative directly reflects the sum of squared coefficients of anti-commuting terms: $C_P''(0) = -4\sum_{u: \{P_u, P\}=0} \lambda_u^2$. By applying a smooth, compactly supported cutoff function $\varphi(\xi)$, an integrable second-order inversion kernel $K_\Lambda(t) = -\frac{1}{2\pi}\int \omega^2 \varphi(\frac{\omega}{2\Lambda}) e^{i\omega t} d\omega$ is derived and normalized into a sampling density $q_\Lambda(t) = \frac{2|K_\Lambda(t)|}{\|K_\Lambda\|_1}$.

In the support discovery stage, the protocol prepares uniformly random product eigenstates $|a\rangle$ in the computational ($Z$) or transversal ($X$) basis, evolves them for $\tau \sim q_\Lambda$, measures in the identical basis to obtain $|b\rangle$, and records the bit-flip displacement $d = a + b \in \mathbb{F}_2^n$. In the symplectic representation, displacements in the $Z$ basis track $X$ components with aggregate mass $W_x(d) = \sum_z \lambda_{(d|z)}^2$, while displacements in the $X$ basis track $Z$ components with mass $W_z(e) = \sum_x \lambda_{(x|e)}^2$. By the kernel inversion theorem, any heavy displacement satisfying $W_x(d) \geq \varepsilon^2$ occurs with probability:
$$\Pr[D = d] \geq \frac{2 W_x(d)}{\|K_\Lambda\|_1} = \Omega\left(\frac{\varepsilon^2}{\Lambda^2}\right)$$
Collecting $N = O(\frac{\Lambda^2}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$ shots with an average shot duration of only $O(1/\Lambda)$ reliably reveals all heavy displacements in sets $\widehat{\Pi}_x$ and $\widehat{\Pi}_z$. Since $\sum_d W_x(d) \leq \Lambda^2$, both projection sets contain at most $O(\Lambda^2/\varepsilon^2)$ elements. Taking their Cartesian product yields candidate set $\widehat{\mathcal{U}}_{\mathrm{proj}} = (\widehat{\Pi}_x \cup \{0\}) \times (\widehat{\Pi}_z \cup \{0\}) \setminus \{0\}$ of size at most $O(\Lambda^4/\varepsilon^4)$, which provably encompasses all interactions with $|\lambda_u| \geq \varepsilon$ within a total evolution time of $O(\frac{\Lambda}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$.

**2. Cross-Pauli Parity Measurement and Global Unbiased Reweighting: Parallel Parameter Estimation from Shared Readouts**
Same-Pauli measurements only capture squared amplitudes, losing the signs of interaction coefficients. To recover signed values, the algorithm exploits cross-correlation functions $F_{P,Q}(t) = 2^{-n}\mathrm{Tr}(e^{iHt} P e^{-iHt} Q)$, whose first derivative at $t=0$ is proportional to the commutator $\mathrm{Tr}([H,P]Q)$, preserving linear sign information. A first-order band-limited kernel $L_\Lambda(t)$ is formed with sampling density $p_\Lambda(t) = \frac{2|L_\Lambda(t)|}{\|L_\Lambda\|_1}$. For any target string, input and measurement bases $(a_i, b_i)$ are assigned by a cyclic permutation rule $(c_i, a_i, b_i) \in \{(X,Y,Z), (Y,Z,X), (Z,X,Y)\}$. The first derivative is non-zero if and only if the intersection size $\kappa = |A \cap B|$ is odd:
$$(F_{A,B}^{(c)})'(0) = 2 \sigma_c(A,B) \lambda_{u_c(A,B)}, \quad \sigma_c(A,B) = (-1)^{(\kappa-1)/2}$$

Rather than dedicating separate experiments to each candidate string, the protocol performs global randomized basis probing: each shot samples a uniform random global basis configuration $C \sim \mathrm{Unif}\{X,Y,Z\}^n$ and records the complete measurement outcome. In classical postprocessing, the same measurement string is reused to evaluate parity observables $Y_u^{(C)}$ for every visible candidate $u$. Any non-zero Pauli string is visible under a random basis $C$ with probability bounded away from zero:
$$q(u) = \Pr[u \in \mathcal{V}(C)] = \frac{1 - (1/3)^{w(u)}}{2} \geq \frac{1}{3}$$
where $w(u)$ is the Pauli weight. Applying an inverse-probability weight yields the globally unbiased estimator $\widetilde{Y}_u = q(u)^{-1} \mathbb{I}[u \in \mathcal{V}(C)] Y_u^{(C)}$, which satisfies $\mathbb{E}[\widetilde{Y}_u] = \lambda_u$ and $|\widetilde{Y}_u| \leq 3\ell_0\Lambda$. Combining with the median-of-means technique, all candidates are simultaneously estimated with only logarithmic overhead in candidate set size $\log |\widehat{\mathcal{U}}_{\mathrm{proj}}|$, requiring no locality or commuting operator partitioning assumptions.

**3. Discrete Grid Adaptation and SPAM Noise Calibration: Overcoming Resolution and Imperfection Barriers**
To accommodate physical hardware limitations where arbitrary continuous durations are unavailable and minimum resolvable time steps $t_0$ exist, the authors prove that as long as the grid spacing satisfies the Nyquist condition $t_0 < \frac{\pi}{6\Lambda}$, the continuous integral discretizes exactly:
$$\int_{\mathbb{R}} K_\Lambda(t) f(t) dt = t_0 \sum_{m \in \mathbb{Z}} K_\Lambda(m t_0) f(m t_0)$$
Sampling integers $m$ proportional to $t_0 |K_\Lambda(m t_0)|$ with truncation $m \leq R/(2\Lambda t_0)$ introduces an error that decays super-polynomially in $R$. Crucially, the characteristic probe duration remains $O(1/\Lambda)$, completely decoupling the required experimental time resolution from the high-precision target $\varepsilon$.

Under a standard local depolarizing SPAM noise model with single-qubit reliability parameters $r_{\rm p}, r_{\rm m} \in (0,1]$, calibrated guarantees are established. In the displacement sieve, noise-induced spurious bit flips do not overwhelm true heavy signals as long as the calibration error satisfies $\xi_1 \lesssim \varepsilon^2/(2\kappa_0 \Lambda^2)$. In the parity stage, local depolarizing noise attenuates the multi-qubit parity signal by $(r_{\rm p} r_{\rm m})^{w(u)}$, which magnifies single-shot variance by $(r_{\rm p} r_{\rm m})^{-2w(u)}$ upon dividing by the known factor. For any $k$-local Hamiltonian where $w(u) \leq k$, this overhead is bounded by a constant $(r_{\rm p} r_{\rm m})^{-2k}$, thereby maintaining the overall asymptotic evolution time scaling $\tilde{O}(\Lambda/\varepsilon^2)$ under noise.

### Loss & Training
Algorithm 3 orchestrates the two stages into a deterministic reconstruction procedure:
1. **Hyperparameter Partitioning**: Internal linear estimation error is set to $\varepsilon_{\mathrm{lin}} = \varepsilon / 6$, and the final truncation threshold is $\theta = \varepsilon / 2$; the overall failure probability $\delta \in (0,1)$ is divided equally ($\delta/2$ for the displacement sieve and $\delta/2$ for parity estimation);
2. **Displacement Sieve Execution**: Runs $L = \lceil C_1 \log(4/\delta) \rceil$ rounds of same-Pauli measurements, collecting $N = \lceil C_0 p^{-1}\log(4\Lambda^2/\varepsilon^2) \rceil$ samples per round (with $p = \varepsilon^2/(4\kappa_0\Lambda^2)$) subject to an evolution time budget $\tau_{\max} = 4\kappa_1 N / \Lambda$;
3. **Median-of-Means Parity Estimation**: Executes cross-Pauli sampling over candidate set $\widehat{\mathcal{U}}_{\mathrm{proj}}$ across $R = \lceil 16 \log(4/\delta) \rceil$ independent blocks, each containing $N = \lceil C_0 \Lambda^2 \varepsilon_{\mathrm{lin}}^{-2} \log(16|\widehat{\mathcal{U}}_{\mathrm{proj}}|) \rceil$ shots, taking the median across blocks $\widehat{\lambda}_u = \operatorname{median}_{r=1}^R \widetilde{\lambda}_r(u)$;
4. **Final Model Filtering**: Identifies estimated support $\widehat{S}_\varepsilon = \{u \in \widehat{\mathcal{U}}_{\mathrm{proj}} : |\widehat{\lambda}_u| > \theta\}$ and outputs $\widehat{H}_\varepsilon = \sum_{u \in \widehat{S}_\varepsilon} \widehat{\lambda}_u P_u$. Theorem 4.1 guarantees that with probability at least $1-\delta$, all true significant terms are captured ($S_\varepsilon \subseteq \widehat{S}_\varepsilon$), all included terms satisfy $|\lambda_u| > \varepsilon/3$, and estimation error is bounded by $\max_{u \in S_\varepsilon} |\widehat{\lambda}_u - \lambda_u| \leq \varepsilon/6$.

## Key Experimental Results

### Main Results
The following table compares the theoretical evolution time complexities and experimental resource requirements across prominent Hamiltonian learning protocols:

| Reference | Interaction Structure | Quantum Control | Ancilla Qubits | IO Measurement Type | Total Evolution Time | Probe Time Resolution |
|---|---|---|---|---|---|---|
| Huang et al. (PRL 2023) | Local & Known Structure | Discrete | No | Entangled / Local | $O(1/\varepsilon)$ | $\sim 1/\varepsilon$ |
| Bakshi et al. (STOC 2024) | Local & Bounded Degree | Discrete | No | Entangled / Local | $O(\log n/\varepsilon)$ | $\sim 1/\varepsilon$ |
| Zhao (arXiv 2023) | Ansatz-free ($M$-sparse) | Continuous / Discrete | Yes | Ancilla Bell / Reversal | $\tilde{O}(M/\varepsilon)$ or $\tilde{O}(\Lambda^3/\varepsilon^4)$ | $\sim \varepsilon$ |
| Hu et al. (arXiv 2024) | Ansatz-free ($M$-sparse) | Discrete | No / Yes | Multi-axis / Deep circuits | $\tilde{O}(M^3/\varepsilon)$ / $\tilde{O}(M^2/\varepsilon)$ | $\sim \varepsilon$ |
| Sinha & Tong (2024) / Abbas et al. (2024) | Ansatz-free ($M$-sparse) | Discrete | Yes | Ancilla / Controlled evolution | $\tilde{O}(M/\varepsilon)$ | $\sim \varepsilon$ |
| Arunachalam et al. (2024) | Ansatz-free ($\Lambda$-bounded) | **No** | Yes | Ancilla Bell measurement | $\tilde{O}(\Lambda^2/\varepsilon^3)$ | $\sim \varepsilon$ |
| **Ours** | **Ansatz-free ($\Lambda$-bounded)** | **No** | **No** | **Pauli Product IO Only** | **$\Theta(\frac{\Lambda}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$** | **$O(1/\Lambda)$ (indep. of $\varepsilon$)** |

### Ablation Study & Numerical Simulations
Numerical simulations evaluate the mean absolute error $\mathrm{MAE}_S = \frac{1}{|S|}\sum_{u \in S} |\widehat{\lambda}_u - \lambda_u|$ across unrestricted sparse Hamiltonians ($n=5, M \in \{4,6,8,10,12\}$) and exact $k$-local Hamiltonians ($n=6, M_{\rm loc}=8, k \in \{2,3,4,5\}$):

| Configuration | System Size / Structural Property | Budget Multiplier | Independent Trials | Mean Absolute Error $\mathrm{MAE}_S$ | Empirical Trend |
|---|---|---|---|---|---|
| Sparse Baseline | $n=5, M=4$, Unrestricted | $1.0 \times \text{Budget}$ | 40 trials | 0.082 | Follows exact $T^{-1/2}$ scaling |
| Sparse Mid-Density | $n=5, M=8$, Unrestricted | $2.5 \times \text{Budget}$ | 40 trials | 0.045 | Follows exact $T^{-1/2}$ scaling |
| Sparse High-Density | $n=5, M=12$, Unrestricted | $5.0 \times \text{Budget}$ | 40 trials | 0.024 | Follows exact $T^{-1/2}$ scaling |
| Locality Ablation $k=2$ | $n=6, k=2, M=8$ | $1.0 \times \text{Budget}$ | 40 trials | 0.076 | Follows exact $T^{-1/2}$ scaling |
| Locality Ablation $k=4$ | $n=6, k=4, M=8$ | $2.5 \times \text{Budget}$ | 40 trials | 0.041 | Follows exact $T^{-1/2}$ scaling |
| Locality Ablation $k=5$ | $n=6, k=5, M=8$ | $5.0 \times \text{Budget}$ | 40 trials | 0.023 | Locality does not degrade rate |
| Discretized Time Grid | Step size $t_0 = 0.2 / \Lambda$ | $2.5 \times \text{Budget}$ | 40 trials | 0.043 | Matches continuous sampling |
| Calibrated SPAM Noise | Depolarizing rate $r_{\rm p}=r_{\rm m}=0.9$ | Calibrated Reweighting | 40 trials | 0.048 | Unbiased error, minor variance |

### Key Findings
- **Exact Convergence to the Statistical Limit**: For both unrestricted sparse and $k$-local Hamiltonians, parameter reconstruction error decays with total evolution time strictly as $T^{-1/2}$ (confirming $T \propto 1/\varepsilon^2$), closely tracking the theoretical SQL benchmark.
- **Coupon-Collector Phenomenon Explains the Logarithmic Overhead**: The lower bound proof establishes that the $\log(\Lambda/\varepsilon)$ term is fundamental and unavoidable. For an ensemble of pairwise anti-commuting blocks, an uncontrolled evolution of duration $\tau$ reveals information about at most one random block with probability $\sin^2(\Lambda\tau) \leq \Lambda\tau$. Discovering all $M = \Theta(\Lambda^2/\varepsilon^2)$ blocks is equivalent to the coupon-collector problem, demanding $\Omega(M \log M)$ informative shots and dictating the $\Omega(\frac{\Lambda}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$ bound.
- **Independence from Ultra-Fine Time Resolution**: Restricting evolution times to a coarse discrete grid $t_0 = 0.2/\Lambda$ yields reconstruction accuracy virtually indistinguishable from continuous sampling, confirming that sub-microsecond or sub-nanosecond pulse resolution is unnecessary.

## Highlights & Insights
- **Experimentally Friendly In Situ Paradigm**: Completely eliminates the need for interleaved coherent controls, ancillary entanglement, and reversed time evolutions, relying solely on product state preparation and readouts to drastically lower physical barriers on analog simulators, ion traps, and superconducting architectures.
- **Harmonizing Band-Limited Sampling with Symplectic Sieving**: Elegant utilization of the operator norm bound reveals the frequency band-limited nature of auto-correlations, circumventing noisy numerical finite differencing and converting support discovery into robust bit-flip counting.
- **Classical Multiplexing of Quantum Measurement Data**: In cross-Pauli characterization, designing odd-intersection parity conditions allows a single batch of experimental readouts to be simultaneously re-used across all visible candidate operators via classical reweighting, circumventing sample proliferation.

## Limitations & Future Work
- **Admitted Limitations**: While probe resolution is decoupled from target accuracy $\varepsilon$, it remains bound to the system energy scale as $O(1/\Lambda)$. Whether Hamiltonian learning can be accomplished with completely arbitrary constant time resolution remains an open challenge.
- **Spotted Limitations**: In the presence of SPAM noise, the variance correction factor scales exponentially with interaction weight $(r_{\rm p} r_{\rm m})^{-2w(u)}$, restricting noise robustness guarantees primarily to $k$-local systems rather than highly non-local dense Hamiltonians.
- **Future Directions**: Extending the framework to learn dissipative Lindbladian generators in open quantum systems, or combining discrete-time sampling with adaptive basis optimization.

## Related Work & Insights
- **vs Zhao (arXiv 2023) / Hu et al. (arXiv 2024)**: Previous ansatz-free methods targeted Heisenberg scaling ($\tilde{O}(M/\varepsilon)$) using deep interleaved circuits or reversed dynamics; this work proves that in control-restricted in situ environments, retreating to the SQL regime ($1/\varepsilon^2$) allows minimal product hardware interfaces with optimal scaling.
- **vs Arunachalam et al. (arXiv 2024)**: The latter required ancillary qubits and Bell measurements in the control-free setting, achieving $\tilde{O}(\Lambda^2/\varepsilon^3)$ evolution time; this work completely eliminates ancillary qubits while tightening the evolution time to the optimal $\tilde{\Theta}(\Lambda/\varepsilon^2)$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first control-free, ancilla-free ansatz-free Hamiltonian learning protocol matching the optimal SQL total evolution time bound.
- Experimental Thoroughness: ⭐⭐⭐⭐ Rigorous mathematical proofs with tight matching lower bounds, supported by simulations across diverse Hamiltonian ensembles; validation on physical quantum hardware would be an ideal addition.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear conceptual narrative, lucid mathematical formulations, and seamless bridging of quantum information theory and practical experimentation.
- Value: ⭐⭐⭐⭐⭐ Provides an experimentally realistic and theoretically foundational reference protocol for in situ quantum Hamiltonian characterization on near-term devices.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Optimal Sequential Tests Yield Log-Optimal e-Processes](https://en.papernotes.org/NeurIPS2026/learning_theory/optimal_sequential_tests_yield_log-optimal_e-processes/)
- [\[NeurIPS 2026\] Optimal Transport Reweighting for Robust Learning under Spurious Correlations and Label Noise](https://en.papernotes.org/NeurIPS2026/others/optimal_transport_reweighting_for_robust_learning_under_spurious_correlations_an/)
- [\[NeurIPS 2026\] Reconciling Causality and Non-Equilibrium Thermodynamics with Hamiltonian Causal Models](https://en.papernotes.org/NeurIPS2026/causal_inference/reconciling_causality_and_non-equilibrium_thermodynamics_with_hamiltonian_causal/)
- [\[NeurIPS 2026\] Training-Free Generative Sampling via Moment-Matched Score Smoothing](https://en.papernotes.org/NeurIPS2026/others/training-free_generative_sampling_via_moment-matched_score_smoothing/)
- [\[NeurIPS 2026\] Optimal and Efficient Contextual Combinatorial Semi-bandits with General Function Approximation](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/optimal_and_efficient_contextual_combinatorial_semi-bandits_with_general_functio/)

</div>

<!-- RELATED:END -->
