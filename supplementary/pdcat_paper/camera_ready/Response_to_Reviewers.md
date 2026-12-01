# Response to Reviewers

**PDCAT 2026 · Paper 696**

**When Is Collaboration Worth the Cost? An Empirical Study of Collaboration Boundaries in Shared-Capacity LLM Agent Systems**

Chenhao Wei and Hong Rao

We thank the reviewers for their constructive comments. We revised the paper and reanalyzed existing records and saved checkpoints. No new LLM serving experiment or raw-result replacement was performed. The revised manuscript remains within 14 pages including references and author information. The responses below reproduce each supplied numbered comment (Reviewer 2’s four suggestions are numbered here for correspondence). Locations refer to the revised manuscript.

## R1-1

> The related work section should be summarized in a table. The table should list key features, assumptions, and limitations of representative studies. It should cover AutoGen, MetaGPT, AgentPrune, RouteLLM, AFlow, Chain of Agents, and SGLang. The final row should state the specific characteristics and contributions of this work. These include shared capacity, a failure-delay-token objective, an information bound, and a serial protocol. Such a summary will clearly highlight the research gap and the novelty of the study.

**Response.** We added a comparison covering all seven requested works and our study. Each row identifies the mechanism/evaluation focus and its scope assumptions; the last row states shared capacity, the failure-delay-token objective, the information bound and serial execution. We verified these characterizations against primary-source abstracts, cited each work, and avoided claims that an extensible framework cannot support an untested capability. The surrounding synthesis explains the distinction between optimizing a team, selecting a model/workflow, serving calls efficiently, and deciding whether to reserve multiple roles under arrivals. The final table explicitly separates Key features, Assumptions, and Limitations / scope. Assumptions identify each studied setup, and resource focus is retained within features. Float placement prevents this table from interrupting the Introduction contribution paragraph.

**Location:** Section 2; Table 1.

## R1-2

> The ranking reversal in Figure 1(a) and Table 2 needs a clearer explanation. Single has the lowest high-load mean, while Always team has the lowest low-load mean. The authors also note that the paired intervals cross zero. Please explain why team waiting and execution costs outweigh success gains at high load. Please explain why Bounded team, Always team, and Single alternate as the best rule in Table 2. Figure 4 shows LOO gains near 1 point but hindsight gains near 11 to 12 points. Please explain the source of this large optimism gap. Please clarify how replay diagnostics differ from deployable routing performance.

**Response.** We added a same-batch high-load worked example: a 10.44-point reduction in failure cost is outweighed by 9.38 waiting, 2.42 execution and 1.06 token points, producing +2.42 cost for Always relative to Single. At low load the balance is −9.56+3.57+2.63+1.08=−2.28. Bounded gates pair reservations with backlog, Always requests pairs on partitioned tasks, and Single avoids extra roles; their realized tiers and success change with occupancy. Table 4 explicitly identifies the four-rate sweep as a separate re-execution. We retain descriptive rather than significant ranking claims. Recomputed principal-rule hindsight/LOO gains are 12.51/1.17 at high load and 10.90/0.96 at low load. Only 7/54 tasks have an unchanged winning rule across all five seeds at either load, illustrating same-seed selection optimism. Hindsight is a recorded-table minimum, not a deployment upper bound. LOO uses known task identities, and both diagnostics splice policy-dependent trajectories; executed policies instead change future queues. The previous Figure 4 is now Figure 3; the token-success scatter is retained as supplemental Figure S1. The high-minus-low change in the waiting contribution is +5.81 objective points; the other contributions together change by approximately −1.12. Thus waiting dominates the accounting shift, without independently identifying a causal effect. Merged evidence is explicitly a descriptive comparison between separate execution blocks matched on task identities, arrivals and seeds; it is not included in the original-evidence sweep test family.

**Location:** Sections 3.3–3.4 and 5.1–5.3, 5.6; Figures 1–3; Table 4.

## R1-3

> Feasibility under low capacity or an extremely low budget requires discussion. Only four reasoner slots limit concurrent coalitions in the shared pool. The scheduler skips tasks that have no feasible candidate. Can team rules still generate feasible schedules when queues are long or budgets are tight? Please describe mechanisms for detecting and responding to infeasible cases. Examples include singleton fallback, admission control, early termination, rescheduling, or scaling. Missing role views currently cause an error, and full-prompt fallback is disabled. Please clarify the deployment risk of this design choice.

**Response.** We audited candidate generation, allocator choice, scheduling and execution. Unavailable tasks remain pending and are retried in later rounds, without a liveness guarantee. FleetRule can select a nonpreferred feasible shape, including a singleton; Natural-Team explicitly waits for its exact planner–reasoner pair. There is no general admission controller, elastic scaling or budget-aware safety fallback. Budgets are checked between calls, potentially stopping before the reasoner or overshooting tokens by one call. The scheduling cutoff stops dispatch/polling; executor shutdown waits for in-flight calls rather than cancelling them, and completion bookkeeping may be incomplete at that boundary. We therefore require completion accounting outside the fully completed episodes analyzed here. Missing role views intentionally raise errors to prevent full-prompt leakage; production use needs validated input contracts and explicit failure handling. We have not represented proposed mechanisms as implemented functionality. All 7,020 primary and 800 natural task records completed without logged execution errors under the tested rates. We now state this positive finite-run feasibility observation while retaining the distinction from starvation freedom or guarantees at lower capacity. Detailed budget and shutdown behavior is retained in supplemental notes S5.

**Location:** Sections 3.1, 4.2 and 6; Table 3; supplemental notes S5.

## R1-4

> Key improvements lack sufficient statistical validation. Team success gains and cost increases rely on only five paired seeds. Several intervals cross zero and are unadjusted for multiple comparisons. Neither the ranking reversal nor the sub-percent effects are statistically established. Please report effect sizes, confidence intervals, and corrected tests. Please separate executed-policy comparisons from causal communication effects. LOO replay cannot bound deployable routing gains. Please avoid presenting descriptive means as verified conclusions.

**Response.** We reanalyzed raw records at the complete-episode level (five paired seeds per load), not at the queued-task level. All contrasts use the same-batch Single baseline. We report mean differences, descriptive paired d_z, unadjusted 95% t intervals, exact two-sided sign-flip tests and Holm adjustment. Families span loads within group and metric: 24 primary, 12 original-evidence sweep and two natural contrasts; objective and success are analyzed separately. These families were fixed for the revision, not retroactively described as preregistered. The exact test assumes sign symmetry/exchangeability; with five pairs its minimum two-sided p is 0.0625. No comparison rejects at 0.05. Natural-Team has observed Delta J=30.91/36.69 and d_z=7.95/8.93 at low/high load, but p=0.0625 and Holm p=0.125 in both cases. T intervals and exact tests use different assumptions; interval exclusion of zero is not used to override the exact result. BH values are also reproducible, and the erroneous universal minimum q=0.75 statement has been replaced: actual primary-objective minimum BH q is 0.15 for the revision family. The audit includes full-precision per-seed differences and success results. We distinguish whole executed-policy comparisons from communication effects because realized tiers, queues and information can change together. Table 6 now shows 12 contrasts: both principal teaming rules, all three learned routers and the natural contrast at both loads. This content-based selection criterion is stated in the caption. Section 5.4 adds success differences of −24.5 percentage points [−28.5,−20.5] and −21.0 [−25.7,−16.3]. All learned-router contrasts except low-load CGAT have higher cost than Single in all five seeds, including low-load MLP. All-seed directional consistency is reported as an observation, not converted into a rejection or population guarantee; test families and CSV estimates are unchanged.

**Location:** Section 4.4; Sections 5.1, 5.4 and 5.6; Table 6; statistical audit and paired_statistics.csv.

## R1-5

> The need for learned routers requires stronger justification. The paper evaluates an MLP, CGAT, and HGNN for candidate ranking. None outperforms the best simple rule in the executed comparisons. Some high-load intervals are also significantly worse than Single. Please justify the graph attention and hypergraph designs. Please provide ablations, feature-importance results, and calibration analyses. Please explain whether router failures come from labels, candidate space, or distribution shift. If simple thresholds suffice, the marginal value of learned components should be stated clearly.

**Response.** We justify MLP as a nonrelational candidate baseline, CGAT as pairwise co-membership modeling and HGNN as coalition/hyperedge aggregation. We re-evaluated deployed and saved ablation checkpoints without LLM calls or retraining, preserving candidate scores and held-out task identifiers. Table 7 reports executed-action cost prediction MSE, agreement with logged exploration (not optimal actions), and regret against untouched myopic costs. Single-seed 600-epoch ablations are distinguished from the 1,200-epoch deployed HGNN. Removing partition/pressure raises MSE from 0.3114 to 0.4046/0.3511; prior/composition removals yield 0.3073/0.3063. The former zero regret after zeroing the myopic-cost feature was an artifact; evaluation now uses untouched costs (5.46). We provide validation block-permutation choice flips and five-bin calibration with per-candidate predictions. MLP/CGAT/HGNN mean objective bias is +1.06/+2.73/+2.96 on the checkpoint-selection split, explicitly not independent calibration. We also reran the separate task-grouped rule-selection CV, identifying it as a different offline action catalogue; posterior load_proxy is excluded from online claims. Sparse labels, instability and policy-induced distribution shift are plausible limitations, not isolated causal diagnoses. No marginal deployment advantage over simple rules is claimed, and no new serving experiments were conducted. Table 7 is separated into deployed checkpoints and matched 600-epoch HGNN ablations. The full-feature diagnostic baseline is explicitly defined. We compare feature deletions within that diagnostic panel, not against the differently trained deployed model; graph models are retained as evaluated hypotheses rather than recommended complexity.

**Location:** Sections 4.2 and 5.6–5.7; Table 7; supplemental notes S3–S4, calibration plot and prediction records.

## R2-1

> A short summary of the distinct experimental groups would help readers more easily distinguish the primary comparison, the four-rate sweep, and the complete-prompt experiment.

**Response.** We added an overview separating the primary comparison (54 tasks, 13 arms, two rates, 130 episodes), the four-rate sweep (54 tasks, five arms, 100 episodes), and the complete-prompt experiment (40 tasks, two arms, two rates, 20 episodes). All use seeds 301–305 and report success and cost components. Repeated low/high points in the sweep are new executions rather than reused primary episodes; values from different batches are not pooled.

**Location:** Section 4; Table 2.

## R2-2

> A small worked example accompanying the collaboration break-even decomposition would make the relationship between success gains and additional deployment costs more intuitive.

**Response.** We added the numerical high-load example from the primary paired episodes. Single success/wait/execution/tokens are 0.400/2.53 s/4.20 s/475, versus 0.574/11.92 s/6.63 s/897 for Always. Using unrounded values gives Delta J=−10.44+9.38+2.42+1.06=+2.42, so the success gain does not offset system costs. The low-load decomposition is also provided. This is an arithmetic illustration, not a universal or statistically established rule.

**Location:** Section 3.3, Equation (4); Section 5.2.

## R2-3

> Where available, providing the prompts, scheduling configuration, and evaluation scripts would further support reproducibility. The missing runtime metadata are already acknowledged transparently.

**Response.** We prepared a local supplementary bundle containing role prompts and views, effective scheduling/model settings, evaluation entry point, original task records, checkpoint-based diagnostics, fixed statistical scripts, per-seed results and figure assets. Input hashes and analyzed package versions are recorded. Archived evidence is kept separate from regenerated analysis, and the evaluation wrapper requires explicit endpoints and a new output directory. Historical server/vLLM/batching metadata remain unavailable, so we do not promise bitwise latency reproduction. The bundle excludes credentials and remote-access scripts. It is prepared for the permitted conference distribution channel; no public repository link or upload completion is claimed.

**Location:** Section 6; accompanying reproducibility package and README.

## R2-4

> The discussion could briefly translate the findings into practical allocation guidance, particularly concerning evidence consolidation and the reservation of multiple role slots under load.

**Response.** We added guidance to assess whether evidence can be consolidated within access/context constraints before adding agents, to evaluate bounded collaboration under light load, and to protect scarce reasoner capacity under high load. We explicitly account for the omitted assembly cost of the merged baseline. Complementarity does not guarantee a positive objective change. Guidance is scoped to evaluation and is not presented as a production scheduling guarantee.

**Location:** Section 6, Practical allocation guidance.

## R3-1

> Please state the main contributions more explicitly at the end of the Introduction, emphasizing the distinction from existing cost-aware routing and agent collaboration studies.

**Response.** We expanded the Introduction to explain the service-level motivation, the distinction between computation and evidence, and the gap between per-query optimization and shared-pool allocation. We state four explicit contributions: shared-capacity allocation affecting concurrent requests; the episode-level cost decomposition; the fixed-view information perspective; and controlled multi-load/complete-prompt studies with statistical and router diagnostics. We distinguish multi-role reservation effects on the service pool from selecting a model for an isolated query and avoid claims of a universally optimal allocator.

**Location:** Section 1, final paragraph.

## R3-2

> Please add a compact summary of the allocation policies, including their teaming conditions and model-tier preferences, to help readers follow the experimental comparisons.

**Response.** We added the requested policy summary, showing partition-dependent teaming, queue cutoffs and expert/frugal preferences among available tiers. Always is the infinite-cutoff rule on partitioned tasks, not forced collaboration on every complete prompt. Natural-Team is separately defined as an exact pair on every task with no singleton fallback. Rule control is the duplicate observable rule logged as Oracle, without future outcomes. The table and text explain that preferences and realized allocations may differ under resource constraints.

**Location:** Section 4.2; Table 3.

## R3-3

> Although weight sensitivity is examined, a brief practical explanation of the default failure and token penalties in Equation (3) would improve interpretability.

**Response.** We explain the reference second-equivalent units: one failure contributes 60 seconds, 400 tokens contribute one second, and waiting/execution each carry unit weight. These values are configured deployment preferences rather than a measured monetary valuation or fitted optimum. The retained fixed-policy sensitivity analysis changes these weights without rerunning queues or training policies; its boundaries remain sample estimates.

**Location:** Section 3.3 after Equation (3); Section 5.8 and Table 8.

## R3-4

> Please clarify how the queue threshold of six tasks for Bounded team was selected and whether this choice was based on development experiments or a heuristic.

**Response.** We clarify that Q belongs to the predefined heuristic grid {0,6,12,24,infinity}; six is one operating point, not a development-selected optimum or post-hoc optimized value. The intended condition is pending queue length at most Q, including the current task. Source inspection found that the historical float32 normalized queue feature can round exact boundary values slightly upward, so the nominal six-task cutoff may exclude q=6. We disclose and preserve that evaluated implementation instead of silently changing the policy underlying the reported results.

**Location:** Section 4.2; Table 3; supplemental notes S5.
