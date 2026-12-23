---
title: >-
  [Paper Note] CasCE: Modeling Event-Controlled Community Evolution for Information Popularity Prediction
description: >-
  CasCE uses propagation events to model community states and forecast growth, achieving the lowest reported errors in six Twitter, Weibo, and APS settings.
tags:
  - AAAI2027
  - Others
  - Information Diffusion
  - Popularity Prediction
  - Community Evolution
content_hash: 517fe8df9a3695eb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/social_computing/casce_modeling_event-controlled_community_evolution_for_information_popularity_p/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/social_computing/casce_modeling_event-controlled_community_evolution_for_information_popularity_p/) for clean math rendering, diagrams, and cross-venue search.

# CasCE: Modeling Event-Controlled Community Evolution for Information Popularity Prediction

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.03879](https://arxiv.org/abs/2612.03879)  
**Code**: [https://github.com/yukun-z/CasCE](https://github.com/yukun-z/CasCE)  
**Area**: Social Computing  
**Keywords**: information diffusion, popularity prediction, community evolution, controlled differential equations, Koopman operators  
**Web**: [https://en.papernotes.org/AAAI2027/social_computing/casce_modeling_event-controlled_community_evolution_for_information_popularity_p/](https://en.papernotes.org/AAAI2027/social_computing/casce_modeling_event-controlled_community_evolution_for_information_popularity_p/)  

## TL;DR

CasCE uses early propagation events to drive community states, then extrapolates cascade growth from those states, obtaining the lowest MSLE and MAPE in all six Twitter, Weibo, and APS settings in Table 2.

## Background & Motivation

Predicting how much further an item will spread requires more than knowing how many people have already engaged with it. Two cascades with equal repost counts can be at very different points: one may still circulate within a single group, while the other has reached several previously inactive groups. DeepCas samples propagation paths from a graph, CTCP updates user and cascade states as events arrive, and VNOIP models a continuous trajectory for overall popularity. These approaches retain different signals, but none is designed specifically to track when individual communities become active and how their activity combines to drive growth.

Adding communities makes it necessary to account for asynchronous events: one group may receive several reposts in rapid succession while another remains quiet. Collapsing those events into static features on a common time grid can obscure their ordering within each interval. Extrapolating individual nodes, on the other hand, would require assumptions about future events and participants. CasCE therefore models different objects on either side of the observation cutoff: community states before it and a cascade-level latent state after it.

**Core idea**: Let irregular repost or citation events drive community states, supervise those states with observed interval growth, and extrapolate the aggregated cascade dynamics as a cue for the final increment prediction.

## Method

### Overall Architecture

The inputs are the cascade graph, timestamped propagation events, and the global interaction graph available at observation cutoff $t_o$; the target is the number of additional participants by $t_p$, $\Delta P=P(t_p)-P(t_o)$. Community Construction and Structural Encoding identifies where propagation occurs within and between groups. Event-Controlled Community Evolution produces track states, Hierarchical Cascade Encoding aggregates them into a sequence across intervals, and Cross-Window Forecasting and Prediction combines the future growth trajectory with observed information to produce a scalar. Dashed diagram arrows show training-only supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed graphs and events"] --> B["Community Construction<br/>and Structural Encoding"]
    B --> C["Event-Controlled<br/>Community Evolution"]
    C --> D["Hierarchical Cascade Encoding"]
    D --> E["Cross-Window Forecasting<br/>and Prediction"]
    E --> F["Future popularity increment"]
    G["Observed growth targets"] -.-> C
    G -.-> D
    H["Future growth targets"] -.-> E
```

### Key Designs

**1. Community Construction and Structural Encoding: partitioning uses the entire observation window**

The model converts the cascade graph at the observation cutoff to an undirected graph and assigns all observed nodes to communities with Louvain. Membership is fixed thereafter. Node and event encoding uses only an early subset, but partitioning is not limited to that subset: activity outside it is still reflected in community statistics. This separates knowing which group an activity belongs to from computing an embedding for each node.

For explicitly modeled nodes, GraphWave uses the bounded cascade graph to characterize a node's structural role in the current cascade, while ProNE's sparse matrix factorization captures its position in the global interaction graph. The model normalizes and gates each view independently, then concatenates and normalizes them. A node can thus contribute useful information to event encoding without being equally informative at both scales (Eq. 1).

**2. Event-Controlled Community Evolution: membership is fixed, but diffusion states change**

CasCE assigns propagation events to tracks by the receiving node's community and drives continuous state evolution with stage-wise events and community context. The observation window is split into $L$ intervals, each with early, middle, and late stages. Communities represented in the explicit inputs receive individual tracks; the other communities share an aggregate track. A track starts from zero in its first active interval and carries its state across subsequent stages. Each explicit event is encoded from the two endpoints and contextual features such as structural difference, propagation timing, and diffusion depth, then pooled by attention for its track and stage. The event summary is zero when no explicit events arrive; the aggregate track always uses statistics and timing rather than a per-event summary.

The state at the start of the stage and the interval context determine the gate on the event summary. The gated summary is added back to the context and combined with the preceding state and a time encoding to generate a control increment. The increment is scaled by stage duration; together the increments define a piecewise-linear control path $X_r(t)$. All tracks share the vector field, but each follows a different path, so the same field can give rise to different changes in state (Eqs. 2–6).

$$
\frac{d h_r(t)}{dt}=F_\theta(h_r(t))\frac{dX_r(t)}{dt}.
$$

Even without new events, historical activity, cross-community interactions, and timing can still move the state. During training, a shared growth head decodes nonnegative growth for the current interval from its endpoint state. Individual tracks reconstruct growth for their own communities, and the aggregate track reconstructs growth across its constituent communities. Current-interval growth and quantities directly derived from it are excluded from track control context. This is same-interval reconstruction, not next-interval forecasting, and the inputs can still be informative about current-interval growth because the model sees the encoded events within that interval (Eq. 7).

**3. Hierarchical Cascade Encoding: compare communities at each time, then connect times**

At the end of each interval, multi-head attention pools only active tracks, including the aggregate track once it is active. A GRU then processes the resulting cascade states chronologically, putting the current community mix in the context of earlier diffusion. The two pooling steps answer different questions: the first selects informative communities within an interval, while the second level of encoding retains the order in which the groups' contributions change (Eqs. 8–9).

The GRU outputs are kept as a sequence to initialize forecasting. Temporal attention also compresses them into one observation-window representation, used to select future dynamics and make the final prediction. A shared decoder reconstructs total cascade growth from each interval's GRU state, giving intermediate states a direct training signal rather than relying only on supervision at the end (Eq. 10).

**4. Cross-Window Forecasting and Prediction: select stable dynamics from the observed cascade**

The forecaster encodes the observed state sequence and takes the last encoded state as the starting point. The full-window representation determines softmax mixture weights over Koopman generators. Each generator combines a skew-symmetric term with strictly negative diagonal damping. The mixture therefore retains a negative-definite symmetric part, constraining latent rollouts without imposing a common transition on every cascade. The paper divides each forecast step into $Q$ equal substeps on the scale of the observation step and composes repeated Cayley transforms to obtain the cascade-specific transition (Eqs. 11–14). This stability constraint applies to the latent state; it does not make the decoded growth curve monotone or guarantee bounded prediction error.

Each future stage decodes a nonnegative increment from the latent state. The trajectory is passed through a stop-gradient and a log transform before encoding, then added by gated residual fusion to the observed representation and scale features. The base estimate also uses a detached trajectory summary. A separate residual correction in log-count space reads undetached future cues, so the final prediction error can still back-propagate to the forecaster (Eqs. 15–18). The final output is not the sum of the stage increments; that sum remains an auxiliary estimate.

### Loss & Training

The main objective is squared log error on the final increment, with $\rho_{\log}(a,b)=[\log_2(a+1)-\log_2(b+1)]^2$. The observation-side objective reconstructs interval-level cascade growth and track growth, and it also supervises the sum of predictions across active tracks with the observed interval-level total. Track loss weights balance the individual and aggregate tracks, emphasizing positive growth for the aggregate track. Forecast supervision uses both stage increments and cumulative increments. The final cumulative target equals the total increment, but the predicted cumulative value is not the output of the main head (Eqs. 19–21). Future targets are not inference inputs.

Training uses AdamW with batch size 64, weight decay $10^{-4}$, and validation early stopping with a patience of 10 epochs. The learning rate is $10^{-3}$ for Twitter and $5\times10^{-4}$ for Weibo and APS. Community states normally have 80 dimensions, except for 96 in the Weibo 0.5-hour setting. Community evolution uses RK4 on Weibo and Dopri5 on the other datasets.

## Key Experimental Results

### Main Results

Twitter contains hashtag cascades, Weibo contains microblog reposts, and APS contains paper citations. The prediction cutoffs are 15 days, 24 hours, and 20 years, respectively. Cascades with fewer than 10 participants in the observation window are excluded; the remainder are randomly split 70%/15%/15%. Under the transductive protocol, the global graph uses observation-window relationships from training, validation, and test splits, but no prediction-window relationships or labels.

MSLE is the mean squared error after adding 1 to both increments and taking base-2 logs. The reported MAPE is a log-space variant: add 2 to both increments, take base-2 logs, divide the absolute difference by the log-transformed ground truth, and average. Lower is better for both. Each cell reports MSLE / MAPE; the strongest external baseline is chosen independently per metric, so it need not be the same model for both.

| Dataset (observation window) | CasCE | Best external baseline in Table 2 | Relative reduction |
|---|---:|---|---:|
| Twitter (1 day) | 4.0543 / 0.3839 | 4.1874 / 0.3889 (both CasFT) | 3.2% / 1.3% |
| Twitter (2 days) | 2.9957 / 0.3485 | 3.2724 / 0.3622 (both VNOIP) | 8.5% / 3.8% |
| Weibo (0.5 hour) | 1.8978 / 0.2279 | 2.1566 / 0.2460 (both VNOIP) | 12.0% / 7.4% |
| Weibo (1 hour) | 1.8063 / 0.2373 | 2.0855 / 0.2636 (both CasDO) | 13.4% / 10.0% |
| APS (3 years) | 1.2031 / 0.2204 | 1.2516 (CasDO) / 0.2263 (CasFT) | 3.9% / 2.6% |
| APS (5 years) | 1.1534 / 0.2526 | 1.1835 / 0.2535 (both VNOIP) | 2.5% / 0.4% |

In the Weibo 1-hour observation setting, CasCE reduces MSLE and log-space MAPE by 13.4% and 10.0%, respectively, relative to the strongest external baseline. These are the largest reductions across the six settings; cross-dataset comparisons alone cannot attribute the gains to the speed of diffusion.

### Ablation Study

The table selects the short-window settings from Table 2 and reports the same two metrics for each variant. The abbreviations designate experimental configurations, not independent baselines.

| Config | Twitter (1 day) | Weibo (0.5 hour) | APS (3 years) | Change |
|---|---:|---:|---:|---|
| CasCE | 4.0543 / 0.3839 | 1.8978 / 0.2279 | 1.2031 / 0.2204 | Full model |
| w/o CM | 4.6012 / 0.3967 | 1.9390 / 0.2382 | 1.2627 / 0.2245 | Treat the cascade as one diffusion unit |
| w/o CE | 4.4840 / 0.3859 | 2.0143 / 0.2464 | 1.2512 / 0.2250 | Remove event-controlled community evolution |
| w/o HCA | 4.4454 / 0.4093 | 1.9865 / 0.2432 | 1.2879 / 0.2299 | Replace the hierarchy with direct aggregation |
| w/o CDF | 4.2526 / 0.3860 | 1.9277 / 0.2354 | 1.2462 / 0.2254 | Remove cross-window dynamics forecasting |

### Key Findings

- **The largest average effect is not the largest in every setting.** The paper reports average error increases of 6.1% and 5.8% without CM. In the Weibo 0.5-hour setting, however, removing CE yields higher errors on both metrics, showing that module importance depends on the setting.
- **The choice of partitioning algorithm depends on the metric.** Table 3 compares six algorithms. On the three short-window settings, Louvain attains the lowest MSLE on all three and the lowest MAPE on Weibo. Greedy Modularity achieves the lowest MAPE on Twitter and APS.
- **Increasing capacity does not always reduce error.** The discussion of Figs. 3–5 reports that $L=12$ is usually near optimal, increasing the state dimension beyond 80 does not consistently help, and a bank of $J=2$ generators is competitive in most settings. Very fine time partitions can make interval-level community growth signals sparse.

## Highlights & Insights

- **Separate topological membership from activity.** Here, evolution means changing latent states for fixed groups, not learning membership changes. This makes interval growth comparable for the same group over time and clarifies which level of modeling supplies the predictive signal.
- **Train intermediate stages on observable targets.** Growth supervision at both track and cascade levels uses existing repost or citation records rather than manual labels. A similar design could be tested for multi-site event forecasting by reconstructing observed increments at each site and across the network, then checking whether those intermediate targets improve the network-wide forecast.

## Limitations & Future Work

- A fixed partition cannot represent groups merging, splitting, or exchanging members during the observation period. The authors propose adaptive partitioning. A strictly online evaluation should also restrict each partition to data available at the time, rather than explaining early states using edges from later in the observation window.
- A transductive global graph and random splits do not test extrapolation over time to new users or platforms. A chronological split with a training-period-only global graph could separately measure cold-start and small-cascade errors.
- This note covers only the body of the preprint. Table 2 does not report uncertainty intervals across random seeds, and the APS 5-year MAPE gap is small; the table alone does not establish statistical significance. The aggregate track also cannot expose differences between its constituent communities.

## Related Work & Insights

- **vs CTCP**: CTCP updates user and cascade representations as events arrive. CasCE assigns events to the receiver's community, preserving a supervised intermediate scale between individual users and the entire cascade.
- **vs CasFT and VNOIP**: These methods also use continuous dynamics to aid future prediction, but primarily model cascade-level growth rates or overall popularity trajectories. CasCE first models community growth within the observation window, then applies cascade-conditioned stable transitions to the aggregated latent state.

## Rating

- Novelty: 4/5. Linking community-track supervision with cross-window forecasting changes more than the final regression head.
- Experimental Thoroughness: 4/5. Three datasets, six settings, and module and partition analyses provide broad coverage, but chronological extrapolation and uncertainty intervals are missing.
- Writing Quality: 4/5. Same-interval reconstruction and future supervision are clearly differentiated; more detail on input limits and correction would help replication.
- Value: 4/5. The paper offers a concrete way to test whether mesoscopic diffusion signals help cascade prediction.
