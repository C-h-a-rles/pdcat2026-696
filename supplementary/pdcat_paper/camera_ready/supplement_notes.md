# PDCAT 2026 Paper 696 reproducibility notes

This package accompanies the camera-ready revision of When Is Collaboration Worth the Cost? It contains the measured task records, paper source, role prompts, effective scheduling settings, checkpoint diagnostics, and scripts used for the reported analyses. It does not claim bitwise reproduction of historical serving latency.

## S1 Experimental groups and provenance

The primary comparison uses 54 tasks, 13 arms, two arrival rates and five seeds: 130 episodes and 7,020 task records. The four-rate sweep uses the same tasks with four original-evidence arms and one merged-evidence singleton: 100 episodes and 5,400 records. Its low/high episodes are separate re-executions, not reused primary outcomes. The actual natural-prompt contrast uses 40 complete prompts, two arms, two loads and five seeds: 20 episodes and 800 records. Three natural IDs overlap the development set and none overlap the primary evaluation set.

The statistical audit includes all primary and natural records and the four original-evidence sweep arms (12,140 records). Merged-evidence records are separately retained for descriptive summaries. Historical all-singleton natural controls are not the Natural-Team experiment. Input hashes distinguish each batch.

Merged evidence and original-evidence sweep arms were executed in separate blocks. Their task IDs, seeds and arrival traces are matched, but this does not eliminate cross-block runtime drift. Merged evidence is therefore explicitly a descriptive cross-block contrast and is outside the 12-comparison original-evidence sweep family. Its mean success across low/mid-low/medium/high is 0.859/0.819/0.778/0.785 versus Single's 0.415/0.419/0.430/0.396. No statistical significance or isolated communication effect is asserted for this cross-block comparison.

## S2 Statistical interpretation

The unit is one complete episode. Tasks share a queue, and the same 40 or 54 tasks are reused across seeds. Neither task records nor cross-validation predictions are treated as independent deployment replicates. The camera-ready analysis fixes families by experiment group and metric, spanning loads: 24 primary, 12 sweep, and two natural contrasts against their respective Single baseline. Objective and success families are separate. These families were fixed at revision time, not preregistered before experiments.

The primary exact test enumerates all 32 signs of five paired episode differences and assumes sign symmetry/exchangeability under the null. Holm controls family-wise error under valid marginal p-values. BH is also retained as a descriptive alternative but is not used to pick favorable conclusions. Minimum exact two-sided p is 0.0625. No contrast rejects at 0.05; this is not proof of equivalence. Unadjusted t intervals assume approximately normal seed differences and may exclude zero even when the exact test does not reject. Standardized d_z is mean difference divided by the sample SD of paired differences and is unstable at n=5.

The previous statement that BH has a universal minimum q of 0.75 for twelve tests was wrong. Twelve p-values of 0.0625 yield twelve BH values of 0.0625. The frozen report gives the actual minima from the current vectors. Earlier task-level inferential tests and the approximately 1.7-point noise-floor interpretation are superseded, not reused.

## S3 Replay versus execution

Hindsight chooses the minimum recorded outcome on the same evaluated seed. LOO chooses using the other four seeds for the same known task identity. Their gains against the best principal fixed rule are respectively 12.5131 and 1.1730 at high load, and 10.8956 and 0.9599 at low load. Only 7 of 54 tasks have the same winning principal rule across all five seeds at either load. These are diagnostics of recorded outcomes, not bounds on online routing. A deployed mixture changes queue evolution and available model tiers.

The separate 5x5 task-grouped CV uses nine fixed-rule actions and observable task features. It is not the executed MLP/CGAT/HGNN candidate-ranking experiment. All predictions and fold/task identifiers are preserved in rule_cv.json. No per-fold or task-level significance is claimed. The historical state-conditioned load_proxy uses same-run Single outcomes; it is posterior diagnostic information, not an online feature, and is excluded from these recomputed CV models and deployment claims.

## S4 Learned-router diagnostics and calibration

Saved MLP, CGAT, and HGNN checkpoints are reevaluated on 224 validation decisions from 14 development tasks; fitting uses 608 decisions from 38 disjoint tasks. Targets are realized executed-action objective divided by 50. Counterfactual outcomes for unexecuted candidates are absent. Agreement means matching logged exploratory actions, not correct or optimal allocation.

The stored 600-epoch, seed-7 ablations are diagnostic models, not replacements for the deployed 1,200-epoch HGNN. Prediction MSE, action agreement, and regret are recomputed from saved weights without LLM calls or retraining. Regret compares chosen versus minimum myopic candidate costs, with the evaluation costs kept untouched even when input cost/composition features are zeroed. The historical no_myopic_cost regret of zero was a measurement artifact; the corrected value is reported in the JSON and paper table.

Feature permutations use seed 20261103, retain original feasibility masks, and measure choice flips. They can create off-distribution feature combinations and are not causal feature importance. Five equal-count prediction bins summarize calibration in objective units. Since this validation set selected checkpoints, calibration is descriptive and potentially optimistic, not independent test calibration. Per-candidate predictions and executed-action targets are included for further audit. Missing counterfactuals, unstable seed-wise labels and endogenous deployment state shifts remain plausible, unisolated explanations of failure.

## S5 Scheduler and low-budget behavior

Candidate generation uses free role instances. No candidate or a None policy choice leaves a task pending; future rounds reconsider it, with no starvation or completion guarantee. FleetRule ranks exact preferred shapes, supersets, then other feasible shapes, so a nonpreferred singleton may be selected. NaturalTeamRule only accepts the exact planner/reasoner pair and otherwise waits. These behaviors are not a general admission-control or SLA fallback mechanism.

The nominal queue grid is 0, 6, 12, 24 and infinity, a heuristic design grid rather than an optimized optimum. The current task is included in pending length. The implementation reconstructs q as 10 times float32(min(queue_length/10,4)). At nominal lengths 6, 12 and 24, rounding yields values slightly above the integers, so <= comparisons can exclude those exact boundaries. Reproduction retains this historical implementation; correcting it would constitute a new policy requiring separate evaluation.

Token and call limits are checked between role calls. A call may overshoot the token budget, and a very low budget can stop before the reasoner. At last-arrival time plus 900 seconds the scheduler breaks its dispatch/poll loop. Executor shutdown waits for in-flight work; it is not cancellation. Some completed calls may then be unobserved in returned records. Historical summary functions condition on served tasks. Therefore low-capacity extensions must report n_tasks, n_served and failures and define deadline accounting before computing service-wide objectives. All analyzed episodes here completed.

Missing role views raise an error instead of silently revealing the full prompt. This enforces the information-partition experiment but requires validated input contracts and explicit error handling in deployment. Admission control, elastic scaling, deadline cancellation and budget-aware safety fallback are not established features. Historical agent success features use benchmark feedback from completed tasks; a deployed router requires equivalent feedback or removal/retraining of these features.

## S6 Conditional load threshold

With b(lambda)=60 delta_success-delta_execution-delta_tokens/400 and h(lambda)=delta_wait, the team advantage is b-h, the negative of the paper's cost difference Delta J. If b is continuous non-increasing, h continuous strictly increasing, and endpoint signs differ, b-h has exactly one zero by continuity and strict monotonicity. This is a sufficient condition, not a property established by four discrete arrival rates. No causal per-task benefit follows from the episode identity.

## S7 Environment and practical reproduction

The operator identifies the AutoDL device as a modified RTX 4080S with 32 GB VRAM; retained boot logs report 32760 MiB total device memory. This is not the retail GPU specification. Three Qwen2.5 AWQ model endpoints share logical role reservations. Historical vLLM version, batching, driver and exact memory-allocation launch flags are unavailable; current analysis package versions are not substitutes for those missing serving records.

First run statistical_analysis.py (Python standard library only). Then run router_diagnostics.py with NumPy, PyTorch and Matplotlib, and rule_cv.py with scikit-learn. Optional run_evaluation.py requires explicit model endpoints and a new output directory; it prints a command unless --execute is supplied. New serving results must be stored separately from archived inputs. The evaluation entry point is supplied, but GPU inference was not rerun for this revision.

The numerical penalty 60 converts failure to reference seconds; token_weight=1/400 converts tokens to reference seconds. These configured preferences are not a measured exchange rate. Fixed-policy sensitivity changes weights without retraining or resimulating queue trajectories.

Figure S1 retains the accepted token-success comparison. Figure S2 gives the descriptive validation calibration plot. The source bundle includes versioned input hashes, complete episode contrasts, corrected router diagnostics and the literature abstracts used to verify the related-work table. Public repository publication and conference supplemental-upload permission have not been assumed.
