# Pooled component catalogue: prospective validation

Fixed subjects: 7;64 episodes each. All54 pre-frozen query labels: {'ABSTAIN': 29, 'UNSCORABLE': 4, 'SCORED': 21}.

K1 uses empirical Pick outcomes at actual successful Open handoffs; M0 uses native component outcomes. Joint q retains failures and same-trajectory T/contact costs. Forecasts and routes are frozen; no refit or rerouting.

Descriptive common-cross-pair MAE contrast K1−M0: 0.06306377424481698; conditional scene95% interval: [-0.03447595994726429, 0.10911800819727141].

Lower relative MAE does not establish absolute accuracy. Implementations are not independent training replicates. Shared64 initializations belong to the familiar21-scene family; this is not scene OOD. Intervals are conditional on fixed training estimates, pointwise and approximate. Nine budget events and27 labels per model are correlated. Missing or abstained routes remain null; no available-only adaptive average. Retrospective regret is limited to at most8 tested subjects. Contact force-sum is not energy.

All query scores and cross-pair errors are in the CSV files; actual control/raw costs remain separately recorded in parent ACTUAL_COSTS.json. Reporting adds zero environment interactions.
