---
date: 2026-10-28
description: '[NeurIPS 2026][Image Generation][Graph Domain Adaptation] DisRFM introduces
  a geometry-aware graph domain adaptation framework that decomposes graph embeddings
  on a constant-curvature Riemannian manifold into geodesic polar coordinates—calibrating
  topology-sensitive radial scales via 1D Wasserstein alignment, preserving scale-normalized
  angular class semantics via confidence-gated radially weighted prototypes, and replacing
  adversarial domain confusion with metric-corrected p…'
tags:
- NeurIPS 2026
- Image Generation
- Graph Domain Adaptation
- Riemannian Flow Matching
- Geodesic Polar Coordinates
- Constant-Curvature Manifold
- Structure-Preserving Alignment
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap/) for clean math rendering, diagrams, and cross-venue search.

# DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00656](https://arxiv.org/abs/2602.00656)  
**OpenReview**: [https://openreview.net/forum?id=mhAWnLhyoC](https://openreview.net/forum?id=mhAWnLhyoC)  
**Area**: Graph Learning  
**Keywords**: Graph Domain Adaptation, Riemannian Flow Matching, Geodesic Polar Coordinates, Constant-Curvature Manifold, Structure-Preserving Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap/](https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap/)  

## TL;DR
DisRFM introduces a geometry-aware graph domain adaptation framework that decomposes graph embeddings on a constant-curvature Riemannian manifold into geodesic polar coordinates—calibrating topology-sensitive radial scales via 1D Wasserstein alignment, preserving scale-normalized angular class semantics via confidence-gated radially weighted prototypes, and replacing adversarial domain confusion with metric-corrected polar Riemannian flow matching—consistently outperforming 20 baselines across node-density, edge-density, and feature shifts.

## Key Contributions
- **Theoretical Characterization of Structural Degeneration and Polar Orthogonality**: Proves via an information and total-variation argument (Theorem 1) that enforcing unconditional domain invariance when graph topology correlates with both the domain and the label collapses label-conditional separation and lowers classification accuracy; further proves first-order Riemannian gradient orthogonality between pure radial and angular endpoint losses under the polar metric (Theorem 2).
- **Polar Endpoint Regularization**: Decomposes graph representations in the origin tangent space of a constant-curvature manifold into a radial scale proxy and an angular direction vector, aligning cross-domain structural scale distributions via sorted 1D Wasserstein-1 distance while aligning class semantics on the unit sphere using confidence-filtered pseudo-labels modulated by an exponential radial reliability prior.
- **Topology-Conditioned Polar Riemannian Flow Matching**: Constructs a stop-gradient entropic optimal transport coupling within each class using four z-score-normalized polar costs (manifold distance, radial difference, spherical angle distance, and pseudo-label confidence), and regresses a curvature-warped polar velocity field weighted by $S_c(r_t)^2$ along geodesic interpolants to achieve stable, low-energy manifold transport without adversarial minimax oscillations.
- **Extensive Empirical Validation and Operational Disentanglement Diagnostics**: Achieves state-of-the-art transfer performance across 9 benchmark datasets under node-density, edge-density, and feature shifts, backed by linear probes, permutation ablations, and counterfactual latent interventions confirming that radius captures structural complexity while angle governs class semantics.

## Background & Motivation
Graph Domain Adaptation (GDA) aims to transfer a graph-level classifier trained on a labeled source domain to an unlabeled target domain under distribution shifts. Unlike standard vector-space domain adaptation, real-world graph shifts simultaneously involve semantic shifts and topological shifts—where graph size, edge density, degree profiles, structural roles, and subgraph motifs vary substantially across domains. Consequently, an effective GDA model must align task-relevant semantic decision boundaries while preserving topology-sensitive variations that remain predictive for target graphs.

However, mainstream GDA methods (such as DEAL and AdaGCN) operate in isotropic Euclidean latent spaces and rely on domain-adversarial training to make source and target embeddings indistinguishable, which suffers from two critical failure modes under severe structural shifts. First, Euclidean alignment induces **Structural Degeneration**: because Cartesian coordinates conflate feature scale and direction across dimensions, topological roles and class-discriminative cues become entangled; forcing domain confusion inevitably erases label-relevant structural variations alongside domain nuisance factors, as evidenced by degraded structural probe accuracy after adversarial alignment. Second, optimizing a minimax game between the graph encoder and domain discriminator causes **Optimization Instability**, yielding oscillatory or poorly conditioned gradients when source and target graph structures diverge sharply. Meanwhile, existing Riemannian and manifold-based graph neural networks mainly focus on single-domain representation learning or apply global moment/diffusion alignment without respecting class-conditional and structure-compatible transport geometry.

To resolve the tension between cross-domain semantic alignment and topological structure preservation, the authors leverage constant-curvature Riemannian manifolds—which naturally accommodate hierarchical and relational graph structures—and express graph embeddings in geodesic polar coordinates around the manifold origin. Without assuming a globally identifiable factorization between topology and semantics, polar coordinates provide an operational regularization bias by separating a scale-sensitive radial component $r$ from a scale-normalized angular component $\mathbf{u}$. **Core idea: embed graphs into a constant-curvature Riemannian manifold decomposed into geodesic polar coordinates, calibrate topology-sensitive radial scales via 1D Wasserstein alignment, align scale-normalized angular directions via confidence-filtered and radially weighted class prototypes, and transport source representations toward compatible target regions via metric-corrected polar Riemannian flow matching.**

## Method

### Overall Architecture
Given labeled source graphs $\mathcal{D}_S = \{(\mathcal{G}_i^S, y_i^S)\}$ and unlabeled target graphs $\mathcal{D}_T = \{\mathcal{G}_j^T\}$, DisRFM first encodes each graph into a constant-curvature Riemannian manifold $\mathcal{M}_c$ ($c<0$ for hyperbolic space $\mathbb{H}^d$, $c=0$ for Euclidean space $\mathbb{E}^d$, and $c>0$ for spherical space $\mathbb{S}^d$) using a Hyperbolic Graph Convolutional Network (HGCN) to obtain graph-level representations $\mathbf{z} \in \mathcal{M}_c$. Through the logarithmic map at the origin $\mathbf{v} = \operatorname{Log}_o^c(\mathbf{z})$, embeddings are projected to the origin tangent space $T_o\mathcal{M}_c$ and decomposed into geodesic polar coordinates $(r, \mathbf{u})$. The framework then operates through two synergistic components: **Polar Endpoint Regularization**, which regularizes endpoint distributions via radial structural calibration ($\mathcal{L}_{\mathrm{rad}}$) and angular semantic alignment ($\mathcal{L}_{\mathrm{ang}}$); and **Topology-Conditioned Polar Flow Matching**, which pairs class- and structure-compatible source–target samples via stopped polar coupling ($\operatorname{sg}(\pi_B)$) and supervises continuous manifold transport along geodesic interpolants via metric-corrected velocity regression ($\mathcal{L}_{\mathrm{FM}}$).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Graphs G_S and Target Graphs G_T"] --> B["Constant-Curvature HGCN Encoding &<br/>Origin Logarithmic Map Log_o^c"]
    B --> C["Riemannian Polar Decomposition & Radial Calibration<br/>r = ||v||, u = v/||v|| and 1D W1 Alignment"]
    C --> D["Confidence-Filtered & Radially Weighted Angular Alignment<br/>Pseudo-Label Mask M_i and Prior exp(-tau*r_T)"]
    C --> E["Stopped Polar Optimal Transport Coupling<br/>Class-Wise 4-Term Normalized Cost & Sinkhorn Plan"]
    D --> E
    E --> F["Metric-Corrected Polar Riemannian Flow Matching<br/>Geodesic Interpolation & S_c(r_t)^2 Velocity Regression"]
    D --> G["Joint Optimization with Source Task Classifier<br/>Target Graph Classification Prediction"]
    F --> G
```

### Key Designs

**1. Riemannian Polar Decomposition & Radial Calibration: Aligning Cross-Domain Topological Scales via 1D Optimal Transport**

To prevent Euclidean domain alignment from conflating scale and direction and erasing graph-size or density cues, DisRFM encodes graphs on a constant-curvature manifold $\mathcal{M}_c = \{x \in \mathbb{R}^d : -c\|x\|^2 < 1\}$ via Möbius matrix-vector multiplication $\mathbf{m}_j^{(l)} = \operatorname{Exp}_{\mathbf{0}}^c(\mathbf{W}^{(l)} \cdot \operatorname{Log}_{\mathbf{0}}^c(\mathbf{h}_j^{(l)}))$ and tangent-space Fréchet mean aggregation (using GIN as the default tangent message-passing backbone). On a geodesic normal ball around the origin $o$, the Riemannian metric takes the warped block-diagonal polar form $ds^2 = dr^2 + S_c(r)^2 d\Omega^2$, where the curvature-dependent conformal factor is:

$$S_c(r) = \begin{cases} \sin(\sqrt{c}r)/\sqrt{c}, & c > 0 \\ r, & c = 0 \\ \sinh(\sqrt{-c}r)/\sqrt{-c}, & c < 0 \end{cases}$$

Mapping each graph embedding $\mathbf{z} \in \mathcal{M}_c$ to the origin tangent space via $\mathbf{v} = \operatorname{Log}_o^c(\mathbf{z})$ yields the radial coordinate $r = \|\mathbf{v}\|_{g_o}$ (measuring geodesic distance from the origin) and the normalized angular direction $\mathbf{u} = \mathbf{v} / \|\mathbf{v}\|_2 \in \mathbb{S}^{d-1}$. Here, $r$ acts as a compact scalar proxy for topological complexity (Theorem 3 proves that when $r$ predicts structural graph statistics with small error, bounding the Wasserstein-1 distance of $r$ directly bounds structural distribution discrepancy). For a minibatch of size $B$, the model sorts source and target radii into order statistics $\mathcal{R}_S = \operatorname{sort}(\{r_S^{(i)}\}_{i=1}^B)$ and $\mathcal{R}_T = \operatorname{sort}(\{r_T^{(i)}\}_{i=1}^B)$, and minimizes the exact 1D Wasserstein-1 distance:

$$\mathcal{L}_{\mathrm{rad}} = \frac{1}{B} \sum_{k=1}^B \left| \mathcal{R}_S[k] - \mathcal{R}_T[k] \right|$$

This quantile-based marginal matching calibrates target radial scales to the source support in $\mathcal{O}(B \log B)$ time without adversarial discriminators, mitigating structural collapse while preserving relative topological diversity within each domain.

**2. Confidence-Filtered & Radially Weighted Angular Alignment: Preserving Class Margins on Scale-Normalized Directions**

With radial coordinates calibrating structural scale, class-discriminative semantics are aligned along scale-normalized angular directions $\mathbf{u} \in \mathbb{S}^{d-1}$ (Theorem 2 proves that purely radial and purely angular endpoint losses have orthogonal Riemannian gradients $\langle \nabla_g \mathcal{L}_{\mathrm{rad}}, \nabla_g \mathcal{L}_{\mathrm{ang}} \rangle_g = 0$). For a target tangent representation $\mathbf{v}_T^{(i)}$ and source classifier weight prototypes $\mathbf{W} = [\mathbf{w}_1, \dots, \mathbf{w}_K]^\top$, the model computes scale-invariant cosine similarities $s_{i,k} = (\mathbf{v}_T^{(i)} / \|\mathbf{v}_T^{(i)}\|_2) \cdot (\mathbf{w}_k / \|\mathbf{w}_k\|_2)^\top$. To avoidmanifold distortion caused by noisy target pseudo-labels $\hat{y}_i = \arg\max_k p(k|\mathbf{v}_T^{(i)})$, DisRFM applies a two-stage reliability mechanism: first, a binary confidence gate $M_i = \mathbb{I}(\max_k p(k|\mathbf{v}_T^{(i)}) > \zeta)$ (with default $\zeta = 0.7$) discards ambiguous boundary predictions; second, because target graphs with unusually large radii $r_T^{(i)}$ lie farther from the shared support under structural shift and exhibit higher pseudo-label error, the radial magnitude is used as a soft reliability weight $\alpha_i = \exp(-\tau r_T^{(i)})$ (with $\tau = 1$ after radial normalization). The resulting angular alignment objective is:

$$\mathcal{L}_{\mathrm{ang}} = \frac{\sum_{i=1}^B M_i \cdot \alpha_i \cdot \ell_{\mathrm{ce}}(\gamma \cdot \mathbf{s}_i, \hat{y}_i)}{\sum_{i=1}^B M_i \cdot \alpha_i + \epsilon}$$

where $\gamma$ is a temperature scaling factor. By decoupling hard confidence screening from soft radial reliability modulation, $\mathcal{L}_{\mathrm{ang}}$ preserves inter-class angular margins (Theorem 4) and suppresses confirmation bias without discarding structurally complex graphs.

**3. Stopped Polar Optimal Transport Coupling: Selecting Class- and Structure-Compatible Source–Target Pairs**

Endpoint regularization alone does not specify how source embeddings should traverse the manifold toward target embeddings; naive random or unconditioned nearest-neighbor pairing often couples mismatched classes and drives trajectories across decision boundaries. DisRFM restricts transport pairing to within each class $y$ between source samples $\mathcal{I}_y^S = \{i : y_i^S = y\}$ and high-confidence target samples $\mathcal{I}_y^T = \{j : M_j = 1, \hat{y}_j = y\}$, defining a four-term normalized polar transport cost:

$$C_{ij}^{(y)} = \widetilde{d}_{\mathcal{M}_c}(z_i^S, z_j^T)^2 + |\widetilde{r}_i^S - \widetilde{r}_j^T|^2 + \widetilde{d}_{\mathbb{S}}(u_i^S, u_j^T)^2 - \log(\rho_j + \epsilon)$$

where $\rho_j = \max_k p(k|\mathbf{v}_T^{(j)})$ is target confidence, and $\widetilde{d}_{\mathcal{M}_c}$, $\widetilde{r}$, and $\widetilde{d}_{\mathbb{S}}$ are z-score normalized within the class minibatch using stop-gradient statistics $\widetilde{A}_{ij} = (A_{ij} - \operatorname{sg}(\mu_A)) / (\operatorname{sg}(\sigma_A) + \epsilon)$. Combining all four normalized terms with unit weights simultaneously enforces manifold locality, structural scale compatibility, directional consistency, and confidence preference without extra cost-balancing hyperparameters. An entropic optimal transport plan $\pi_y^\star = \arg\min_{\pi \in \Pi(\mu_y, \nu_y)} \langle \pi, C^{(y)} \rangle + \varepsilon_{\mathrm{ot}} \sum_{i,j} \pi_{ij}(\log \pi_{ij} - 1)$ is solved between the uniform source marginal $\mu_y$ and confidence-weighted target marginal $\nu_y(j) = \rho_j / \sum_{l \in \mathcal{I}_y^T} \rho_l$, and aggregated across classes into $\pi_B = \operatorname{Normalize}(\sum_y \pi_y^\star)$. Crucially, $\operatorname{sg}(\pi_B)$ is detached from backpropagation so that the coupling acts purely as a stable sampling measure rather than backpropagating noisy gradients through Sinkhorn iterations.

**4. Metric-Corrected Polar Riemannian Flow Matching: Regressing Curvature-Coupled Velocity Fields Along Geodesics**

Treating radial and angular trajectories as independent Euclidean flows would ignore the metric coupling factor $S_c(r)^2$ in $ds^2 = dr^2 + S_c(r)^2 d\Omega^2$ and produce non-geodesic distortion. For each coupled pair $(\mathbf{z}_i^S, \mathbf{z}_j^T) \sim \operatorname{sg}(\pi_B)$ and time $t \sim \mathcal{U}[0,1]$, DisRFM forms the constant-speed geodesic interpolant $\mathbf{z}_t = \gamma_{ij}(t) = \operatorname{Exp}_{\mathbf{z}_i^S}^c(t \operatorname{Log}_{\mathbf{z}_i^S}^c(\mathbf{z}_j^T))$ and computes its exact tangent velocity via parallel transport $\xi_t = P_{\mathbf{z}_i^S \to \mathbf{z}_t}^c(\operatorname{Log}_{\mathbf{z}_i^S}^c(\mathbf{z}_j^T))$, decomposing $\xi_t$ at $\mathbf{z}_t = (r_t, u_t)$ into analytical radial velocity $\dot{r}_t = dr_{\mathbf{z}_t}[\xi_t]$ and spherical angular velocity $\dot{u}_t = du_{\mathbf{z}_t}[\xi_t] \in T_{u_t}\mathbb{S}^{d-1}$. A neural velocity field $\mathbf{v}_\psi(z_t, t) = a_\psi(\mathbf{z}_t, t)\partial_r + b_\psi(\mathbf{z}_t, t)$ is then trained with the metric-corrected polar flow matching loss:

$$\mathcal{L}_{\mathrm{FM}} = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, (\mathbf{z}_i^S, \mathbf{z}_j^T) \sim \operatorname{sg}(\pi_B)} \Big[ |a_\psi(\mathbf{z}_t, t) - \dot{r}_t|^2 + S_c(r_t)^2 \|b_\psi(\mathbf{z}_t, t) - \dot{u}_t\|_{\mathbb{S}}^2 \Big]$$

The curvature-dependent warping factor $S_c(r_t)^2$ weights angular velocity errors according to the exact Riemannian metric at radius $r_t$. By the Riemannian Gronwall inequality (Theorem 5), driving $\mathcal{L}_{\mathrm{FM}}$ to zero bounds the expected geodesic endpoint distance between learned trajectories and target representations by $C_{\mathrm{geo}}e^{L_v}\sqrt{\mathcal{L}_{\mathrm{FM}}}$.

### Loss & Training
DisRFM jointly optimizes source classification accuracy, polar endpoint regularization, and Riemannian flow transport under the total objective:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{task}} + \lambda_1 \mathcal{L}_{\mathrm{rad}} + \lambda_2 \mathcal{L}_{\mathrm{ang}} + \lambda_3 \mathcal{L}_{\mathrm{FM}}$$

where $\mathcal{L}_{\mathrm{task}} = \mathbb{E}_{(\mathcal{G}_S, y_S) \sim \mathcal{D}_S}[-\log p(y_S | \mathbf{v}_S)]$ is the standard cross-entropy loss on full source tangent representations $\mathbf{v}_S = \operatorname{Log}_o^c(f_\theta(\mathcal{G}_S))$ with classifier $p(y|\mathbf{v}_S) = \operatorname{Softmax}(\mathbf{W}\mathbf{v}_S + \mathbf{b})$. All experiments use a 3-layer HGCN (hidden dimension 128, GIN message passing), curvature $c = -1.0$, confidence threshold $\zeta = 0.7$, loss weights $\lambda_1 = \lambda_2 = \lambda_3 = 0.1$, and Adam optimizer ($\text{lr} = 1 \times 10^{-4}$, weight decay $1 \times 10^{-12}$). The per-batch time complexity is $\mathcal{O}(L(|\mathcal{E}|d + |\mathcal{V}|d^2) + B^2 d)$.

## Key Experimental Results

DisRFM is evaluated across two major domain-shift settings: (1) **Structure-based domain shifts**, where PROTEINS, NCI1, Mutagenicity, and ogbg-molhiv are partitioned into 4 subdomains (0, 1, 2, 3) by node density and edge density (reporting Accuracy % on TUDatasets and ROC-AUC % on ogbg-molhiv over 5 runs); and (2) **Feature-based domain shifts** across DD, PROTEINS, COX2, COX2_MD, BZR, and BZR_MD.

**Table 1: Graph classification accuracy (%) under node-density, edge-density (Mutagenicity), and feature shifts (Table 1)**

| Category | Method | Node: M0$\to$M1 | Node: M0$\to$M2 | Node: M0$\to$M3 | Edge: M0$\to$M1 | Edge: M0$\to$M2 | Edge: M0$\to$M3 | Feat: P$\to$D | Feat: D$\to$P | Feat: C$\to$CM | Feat: CM$\to$C | Feat: B$\to$BM | Feat: BM$\to$B |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| General GNN | GCN | 64.1±1.4 | 65.5±2.0 | 56.9±2.1 | 66.3±1.7 | 63.6±1.4 | 56.0±1.4 | 48.9±2.0 | 60.9±2.3 | 51.2±1.8 | 66.9±1.8 | 48.7±2.0 | 78.8±1.7 |
| General GNN | GIN | 66.5±2.1 | 52.0±1.7 | 53.7±1.7 | 67.1±1.7 | 54.2±2.6 | 55.4±1.9 | 57.3±2.2 | 61.9±1.9 | 53.8±2.5 | 55.6±2.0 | 49.9±2.4 | 79.2±2.8 |
| Manifold GNN | dDGM | 79.1±0.4 | 70.3±0.5 | 63.9±0.3 | 76.5±1.3 | 69.0±1.3 | 67.0±0.4 | 59.0±1.8 | 63.3±1.5 | 58.4±2.7 | 74.3±1.2 | 53.6±1.6 | 79.2±1.5 |
| Manifold GNN | RieGrace | 78.5±1.3 | 70.6±1.4 | 62.8±1.3 | 76.4±0.5 | 68.9±0.6 | 66.1±1.2 | 59.8±1.4 | 63.8±1.3 | 56.8±2.1 | 66.6±1.4 | 52.2±2.3 | 78.9±2.0 |
| Euclidean GDA | DEAL | 77.1±0.9 | 70.9±0.9 | 60.3±1.1 | 76.6±1.6 | 70.6±1.2 | 60.2±2.1 | 61.7±2.0 | 60.0±1.5 | 52.7±2.7 | 69.4±2.9 | 52.4±2.9 | 78.6±1.4 |
| Euclidean GDA | GAA | 79.3±1.2 | 71.2±0.7 | 65.6±1.3 | 77.5±1.2 | 70.0±1.2 | 66.5±1.3 | 62.4±0.6 | 64.1±0.8 | 59.4±1.8 | 78.4±1.2 | 57.2±3.3 | 78.5±3.0 |
| Euclidean GDA | TDSS | 63.6±1.3 | 56.7±1.6 | 54.7±1.0 | 71.6±1.5 | 67.3±1.0 | 55.4±1.6 | 61.9±1.1 | 63.6±1.9 | 56.8±1.3 | 77.0±2.6 | 56.6±1.1 | 79.1±2.4 |
| Manifold GDA | GOTDA | 77.3±1.3 | 69.9±1.7 | 65.3±1.2 | 76.1±1.2 | 68.5±0.8 | 65.8±0.6 | 62.1±1.5 | 63.2±1.7 | 58.5±2.1 | 78.2±1.1 | 57.0±1.7 | 78.9±2.6 |
| Manifold GDA | GeoAdapt | 76.9±1.5 | 68.7±1.4 | 60.1±1.3 | 75.5±1.2 | 67.5±1.2 | 60.5±0.6 | 63.1±1.2 | 64.0±1.4 | 56.7±1.7 | 78.3±2.1 | 57.5±2.7 | 78.5±2.2 |
| **Ours** | **DisRFM-$\mathbb{E}^n$** | 79.4±0.7 | 71.0±1.0 | 65.2±0.2 | 77.6±0.4 | 70.2±1.2 | 66.1±0.3 | 61.9±1.0 | 63.0±2.0 | 56.5±1.9 | 78.2±1.0 | 56.8±2.4 | 78.9±1.3 |
| **Ours** | **DisRFM-$\mathbb{S}^n$** | 79.7±0.7 | **72.0±1.0** | 65.9±0.9 | 78.0±0.5 | 71.0±0.6 | **68.2±1.0** | **63.8±1.2** | 64.0±2.7 | **59.7±1.4** | 78.4±2.1 | 57.5±1.8 | 79.1±1.0 |
| **Ours** | **DisRFM-$\mathbb{H}^n$** | **79.8±0.8** | 71.7±0.7 | **66.7±0.8** | **78.3±0.7** | **71.3±0.4** | 67.7±0.9 | 63.3±1.3 | **64.4±1.6** | 58.3±2.2 | **79.0±2.5** | **58.0±1.9** | **79.4±1.7** |

**Table 2: Operational disentanglement probes, feature permutations, and flow trajectory diagnostics (Tables 6, 7, 8, 11, 12)**

| Diagnostic Dimension | Evaluation Metric / Setup | Radial / Baseline Result | Angular / Full Model Result | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **Structural Correlation (Table 6)** | Correlation of radius $r$ with $|V|$ and $|E|$ | Pearson: 0.5366 ($|V|$), 0.6076 ($|E|$) | Partial Corr given $y$: 0.5227 ($|V|$), 0.5949 ($|E|$) | Radius $r$ captures substantial graph-size complexity independent of class labels |
| **Linear Structure Probe (Table 7)** | Ridge regression for edge count ($R^2 \uparrow$ / $\text{MAE} \downarrow$) | $r$ only (1D): $R^2=0.4454$, MAE $=8.78$ | $u$ only (128D): $R^2=0.0812$; $r+u$: $R^2=\mathbf{0.7072}$ | 1D radius $r$ is far more linearly predictive of topology than 128D angle $u$; combined beats tangent baseline ($0.5113$) |
| **Semantic Probe & Permutation (Table 8)** | Source / Target classification accuracy (%) | $r$ only: 59.41% / 63.19%; Orig $r$ + Shuffled $u$: 50.83% / 53.04% | $u$ only: 91.79% / 78.41%; Shuffled $r$ + Orig $u$: 90.77% / 77.77% | Class semantics reside almost entirely in angle $u$; shuffling $r$ drops target acc by only 0.64%, whereas shuffling $u$ collapses it to chance |
| **Coupling Precision (Table 11)** | Oracle same-class pairing precision (%) | Random: 50.55%; Global NN: 77.31% | Pseudo-label class NN: 79.15%; **Confidence-gated (Ours): 81.33%** | Confidence-gated polar coupling filters uncertain boundary samples to provide cleaner flow supervision |
| **Trajectory Analysis (Table 12)** | Radial $W_1$ / Angular drift / Crossings / Energy | Radial $W_1$: $0.4176 \to \mathbf{0.0000}$; Euclidean Energy: $0.0246$ | Angular drift $AD_{\mathrm{ang}}$: $0.1533\text{ rad}$; Crossings: **0.00%**; Hyperbolic Energy: **0.0033** | Riemannian flow eliminates radial discrepancy with minimal angular drift, zero boundary crossings, and $7.5\times$ lower path energy |

In counterfactual latent-space interventions (Tables 9 & 10), scaling radius $r$ from $0.5\times$ to $2.0\times$ while fixing angle $u$ monotonically increases predicted node count from $30.77$ to $32.67$ while leaving class probability completely unchanged ($68.52\%$); conversely, interpolating angle $u$ between Class 0 and Class 1 while fixing $r$ keeps predicted node count constant at $31.45$ while smoothly flipping class probability from $6.66\%$ to $68.52\%$. Across full 12-pair transfer benchmarks (Tables 17–24), DisRFM-$\mathbb{H}^n$ excels under extreme structural shifts (e.g., PROTEINS edge-density P0$\to$P3: $75.9\%$ vs. GCN $24.0\%$ and DEAL $63.7\%$; ogbg-molhiv edge-density H2$\to$H3: $77.2\%$ AUC vs. DEAL $69.6\%$).

## Ablation Study

The authors evaluate four ablation variants across all 12 transfer directions on Mutagenicity, PROTEINS, NCI1, and ogbg-molhiv: (1) `w/o FM` (removing topology-conditioned polar flow matching); (2) `w/o RA` (removing radial structural calibration $\mathcal{L}_{\mathrm{rad}}$); (3) `w/o AA` (removing angular semantic alignment $\mathcal{L}_{\mathrm{ang}}$); and (4) `w/o PE` (disabling polar endpoint disentanglement entirely).

**Table 3: Ablation results across representative transfer tasks on Mutagenicity, PROTEINS, NCI1, and ogbg-molhiv (%, Tables 2, 13–16)**

| Model Variant | Mutagenicity M0$\to$M1 | Mutagenicity M3$\to$M0 | Mutagenicity M2$\to$M1 | PROTEINS P0$\to$P1 | PROTEINS P0$\to$P3 | NCI1 N0$\to$N1 | NCI1 N1$\to$N0 | ogbg-molhiv H0$\to$H1 | ogbg-molhiv H2$\to$H3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DisRFM w/o FM (no flow matching) | 76.2 | 66.2 | 81.1 | 74.6 | 72.0 | 68.4 | 78.4 | 65.1 | 74.8 |
| DisRFM w/o RA (no radial calibration) | 76.9 | 67.1 | 82.0 | 75.3 | 73.4 | 68.9 | 78.2 | 66.1 | 75.7 |
| DisRFM w/o AA (no angular alignment) | 76.4 | 66.0 | 81.3 | 75.1 | 72.9 | 67.8 | 78.7 | 64.9 | 74.3 |
| DisRFM w/o PE (no polar endpoint reg.) | 75.9 | 64.8 | 80.0 | 74.2 | 71.9 | 67.0 | 77.6 | 64.5 | 74.0 |
| **DisRFM (Full Model)** | **78.3** | **69.2** | **83.3** | **77.0** | **75.9** | **70.2** | **80.6** | **67.4** | **77.2** |

Key observations: (1) Removing polar endpoint regularization (`w/o PE`) causes the steepest drop across every dataset (e.g., $-4.4\%$ on Mutagenicity M3$\to$M0 and $-4.0\%$ on PROTEINS P0$\to$P3), confirming that separating radial scale from angular direction is essential for preventing structural degeneration; (2) dropping either angular alignment (`w/o AA`) or radial calibration (`w/o RA`) degrades accuracy by $1.3\%\sim 3.2\%$, validating their complementary endpoint roles; and (3) removing flow matching (`w/o FM`) consistently lowers accuracy by $2.0\%\sim 3.9\%$, demonstrating that explicit geodesic trajectory supervision is required beyond endpoint regularization. Sensitivity analysis confirms optimal performance at curvature $c=-1.0$, confidence threshold $\zeta=0.7$, and loss weights $\lambda_1=\lambda_2=\lambda_3=0.1$.

## Limitations & Future Work
- **Fixed Constant Curvature Across Graphs**: DisRFM embeds each graph into a single manifold with fixed curvature $c$ (default $c=-1.0$), which may be suboptimal for graphs combining heterogeneous local geometries (e.g., cyclical motifs alongside tree-like hierarchies); future work will explore learnable adaptive curvature and mixed-curvature product manifolds.
- **Univariate Radial Proxy for Structural Complexity**: While the scalar radius $r$ effectively captures global scale statistics such as node and edge counts, it does not provide a globally identifiable factorization for fine-grained structural variations among equal-sized graphs; extending the structural proxy to multi-dimensional polar subspaces is a promising direction.
- **Extension to Heterogeneous and Generative Graph Tasks**: Current evaluations focus on homogeneous graph-level binary classification; the authors plan to extend topology-conditioned Riemannian flow matching to heterogeneous graphs, node-level domain adaptation, and cross-domain graph generation.

## Related Work
- **vs. DEAL / SGDA / GAA / TDSS (Euclidean Graph Domain Adaptation)**: Euclidean GDA methods enforce domain invariance via adversarial discriminators, contrastive alignment, or graph smoothness, which often erases domain-correlated topological cues and suffers from minimax instability; DisRFM decouples radial structural scale from angular semantics in Riemannian polar coordinates and replaces adversarial training with stable geodesic flow matching.
- **vs. dDGM / RieGrace / ProGDM / D-GCN (Manifold Graph Neural Networks)**: While these methods leverage hyperbolic or mixed-curvature manifolds to improve single-domain graph representations, they lack explicit cross-domain alignment mechanisms; DisRFM builds upon HGCN encodings with 1D radial Wasserstein calibration, confidence-filtered angular alignment, and class-conditioned Riemannian flow transport.
- **vs. GOTDA / MASH / GeoAdapt (Manifold Domain Adaptation)**: Prior manifold adaptation methods align Grassmann subspaces, diffusion manifolds, or Siegel geometric moments globally across all coordinates; DisRFM exploits the block-diagonal polar metric on constant-curvature manifolds to separate structural scale calibration from semantic direction alignment while preserving metric coupling along flow trajectories.

## Code & Resources
- **arXiv Preprint**: [https://arxiv.org/abs/2602.00656](https://arxiv.org/abs/2602.00656)
- **OpenReview Forum**: [https://openreview.net/forum?id=mhAWnLhyoC](https://openreview.net/forum?id=mhAWnLhyoC)
- **Benchmark Datasets**: TUDataset ([https://chrsmrrs.github.io/datasets/](https://chrsmrrs.github.io/datasets/)) and Open Graph Benchmark ([https://ogb.stanford.edu/](https://ogb.stanford.edu/))
- **Code Repository**: Not publicly released in the manuscript yet.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning Domain Trajectories with Flow Matching for Gradual Domain Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/learning_domain_trajectories_with_flow_matching_for_gradual_domain_adaptation/)
- [\[NeurIPS 2026\] Total Variation Rates for Riemannian Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/total_variation_rates_for_riemannian_flow_matching/)
- [\[NeurIPS 2026\] Revisiting Diffusion Fine-Tuning for Unsupervised Domain Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_fine-tuning_for_unsupervised_domain_adaptation/)
- [\[NeurIPS 2025\] Vicinity-Guided Discriminative Latent Diffusion for Privacy-Preserving Domain Adaptation](../../NeurIPS2025/image_generation/vicinity-guided_discriminative_latent_diffusion_for_privacy-preserving_domain_ad.md)
- [\[NeurIPS 2026\] Direct Product Flow Matching: Decoupling Radial and Angular Dynamics for Few-Shot Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/direct_product_flow_matching_decoupling_radial_and_angular_dynamics_for_few-shot/)

</div>

<!-- RELATED:END -->
