The crossing observed for this pair in WP10A was not confirmed on the new initial states.

A: Open Fast(seed7001) → Pick Fast(seed7000); B: Open Gentle(seed7000) → Pick Gentle(seed7001).

Each combination has128 episodes, with all failures retained. T is control steps; C is the native cumulative robot-force sum, not energy. Pairing concerns scene/initial state/process block, not bitwise trajectories.

## Prespecified primary tests

| Direction | Preferred hits/128 | Other hits/128 | Difference | Scene one-sided95% lower | Bootstrap-tail p | Holm p | Confirmed |
|---|---:|---:|---:|---:|---:|---:|---|
| H-tight (A) | 36 | 28 | 0.0625 | -0.00757865 | 0.07335 | 0.1467 | False |
| H-loose (B) | 68 | 59 | 0.0703125 | -0.00775194 | 0.0739 | 0.1467 | False |

Both differences must be positive with Holm p<.05 to confirm the crossing. The20000 paired scene-cluster resamples use an episode-weighted ratio. The prespecified p is P*(d*<=0), not a null-centered test. One-sided bounds are pointwise, not simultaneous. This approximate finite-cluster bootstrap is not an exact calibration guarantee; zero tail frequency is not certainty.

## All nine fixed resource budgets

| D (control steps) | C (native force-sum units) | A hits/128 | B hits/128 | A−B |
|---:|---:|---:|---:|---:|
| 93 | 4511.79437256 | 22 | 21 | 0.0078125 |
| 93 | 6040.7138526 | 36 | 28 | 0.0625 |
| 93 | 8352.91626975 | 42 | 29 | 0.101562 |
| 97 | 4511.79437256 | 25 | 26 | -0.0078125 |
| 97 | 6040.7138526 | 50 | 38 | 0.09375 |
| 97 | 8352.91626975 | 64 | 42 | 0.171875 |
| 106 | 4511.79437256 | 32 | 39 | -0.0546875 |
| 106 | 6040.7138526 | 59 | 68 | -0.0703125 |
| 106 | 8352.91626975 | 88 | 81 | 0.0546875 |

## Sensitivity analyses and resources over all episodes

| Direction | Batch95% interval | Batch-tail p | Exact one-sided McNemar p | Discordant preferred/other |
|---|---|---:|---:|---|
| H-tight | [0, 0.148438] | 0.0446 | 0.107664 | 20/12 |
| H-loose | [-0.0234375, 0.164062] | 0.08165 | 0.105512 | 25/16 |

Batch bootstrap and nominal McNemar (treating128 pairs as exchangeable independent pairs) are sensitivity analyses only and do not alter the primary decision. The other two C limits are descriptive, not added confirmatory tests.

| Combination | Native success/128 | Mean T, all episodes | Mean C, all episodes |
|---|---:|---:|---:|
| A | 109 | 99.2188 | 6339.29 |
| B | 117 | 104.117 | 5613.32 |

## Scope and limitations

There are21 observed scene clusters and8 process blocks; variable cluster sizes retain episode weighting.

The pair was selected after WP10A and fixed before this collection. This tests that pair, not solver selection or global optimality over the catalogue. The128 new initial states come from the familiar21 scene families, not new-scene generalization; bootstrap replicates are not independent RL training seeds. Nonsignificance does not establish equivalence, noninferiority or absence of an effect. Earlier validation outcomes are not merged.

[RESULTS.json](../../data/wp11_results.json) · [PLAN.json](../../data/wp11_plan.json) · [ACTUAL_COSTS.json](../../data/wp11_actual_costs.json) · F1 is regenerated from the stored results by the repository plotting command
