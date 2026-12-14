# Clarifications accompanying the original presentation

The submitted PowerPoint is preserved unchanged. These notes correct or qualify its claims using the sealed study records. Slide numbers refer to the 15-slide deck, including the title page. The [model note](model.md) gives the corrected mathematical definitions; [data/SOURCES.json](../data/SOURCES.json) maps repository exports to study-relative originals.

| Slide | Clarification |
|---|---|
| **8 — composition formula** | For successful output $z$, use $(L\star K)(c,z\mid x)=\sum_y\sum_{a+b=c}K(a,y\mid x)L(b,z\mid y)$. The displayed formula omits the sum over cost splits. Continuous resources require kernel integration. Upstream failure retains its cost; downstream failure retains both costs. |
| **10 — freezing** | Freeze timing is study-specific. WP9's new prospective Open→Pick validation, WP10A's new validation, and WP11's fixed-pair confirmation had their respective decisions frozen before new outcomes. **WP9 Close E4 is retrospective**: its choices were recorded before its scoring pass, but the underlying validation outcomes had already been inspected. It is not a new blind confirmation. |
| **11 — Q1 prediction error** | The rounded M0/K1 MAEs, **0.105/0.044** for seed7000 and **0.093/0.042** for seed7001, average **400** resource-grid points, not 409. Nine additional query points were scored separately. Each four-fold split fits 12 designs and predicts four excluded designs, but all 16 designs were physically measured: 16 configurations × one repeat per design. Grid locations were defined using the full revealed SCREEN data. Paired configuration-bootstrap intervals for M0−K1 grid MAE exclude zero in both seeds; regret intervals cross zero. This is design holdout within familiar contexts, not new-scene generalization or a 12-design physical-cost claim. |
| **12 — budget-dependent choices** | WP10A's apparent crossing is exploratory. WP11 then tested the fixed pair on 128 new initializations in the same 21 scene families. The two directional gains were 8/128 and 9/128; both Holm-adjusted approximate bootstrap-tail values were **0.1467**. The crossing was **not confirmed**. Separately, the WP9 prospective O4/P2 result at $D=106,C\approx6041$ was 38/64 versus Original's 29/64; **both M0 and K1 chose that tuple**. This supports that particular selected route, not K1-specific superiority. The tight-budget negative result remains part of the evidence. |
| **13 — Close choices** | Chain K1 matched the realized best measured candidate at six budgets versus native M0 at three; this is a **retrospective four-candidate comparison**, not unseen-combination generalization. All four candidates had been measured. K1's zero argmax regret does not imply calibrated probabilities: Fast remains overestimated, and the proposed opening-feature model falls back entirely to K1 because telemetry is missing. The original $p=0.5$ queries still abstain. The six-point raw-max rule also differs from the earlier conservative “retain Original if the advantage is fewer than two TRAIN hits” rule. |
| **14 — cross-study and sample-count limits** | The native Pick counts 61–64/64 and chain count 447/448 concern the **speed-dial** catalogue. The shared frozen choice at $D=106,C\approx6041$ concerns **WP9's fine-tuned** catalogue. They are not one experiment. Speed K1 used 256 upstream samples per retained Open and 111–113 downstream samples per Pick; native models used 64 per candidate, so “native models use more data” is incorrect here. Speed had no unseen P5 design to score; its unseen-design MAE is undefined, not evidence of equal prediction quality. No input-distribution TV distance was measured. Native-versus-chain Close also changes bowl presence and evaluation split, so the discrepancy is not a causal estimate of input drift alone. |

Two earlier slides also need qualifications. On slide4, “Fast” and “Gentle” name reward variants, not guaranteed effects; Fast can be slower than Original, but is not literally the slowest Open variant in seed7000. On slides6–7, the absence of an established useful state order is not an impossibility theorem for ordinary co-design. Predicting all 49 tuples does not mean that this study learned them from 14 isolated component experiments.

## Negative findings that should remain visible

WP10A's primary three previously unmeasured pairs did not establish a K1 advantage. Mean K1−M0 prediction MAE was **+0.0631**, with a scene-cluster interval **[−0.0345,+0.1091]**. Its seven measured validation tuples are not a complete 49-design oracle. WP9's tight-budget route lost 8/64 hits against Original. The speed study did not confirm adaptive budget-dependent superiority. None of these null or negative results establishes equivalence; shared parents and scene clusters also limit independent replication claims.

## Sealed evidence locations

The following are paths relative to the original study root, not required absolute workstation paths:

- `outputs/wp9_component_solver_20261207_v1/REPORT_ZH.md`, `seed7000/E1_metrics.csv`, `seed7001/E1_metrics.csv`, and `CLOSE_FINAL_INTERPRETATION_ZH.md`.
- `outputs/wp9_prospective_val_20261207_v1/REPORT_ZH.md`.
- `outputs/wp10a_pooled_catalogue_20261207_v1/INTERPRETATION_ZH.md`.
- `outputs/wp11_tradeoff_confirmation_20261207_v1/REPORT_EN.md`.
- `outputs/wp10_speed_dial_20261207_v1/INTERPRETATION_ZH.md` and `FROZEN_CHOICES.json`.

The reports distinguish metadata-matched initializations from bitwise identical physical trajectories. Contact $C$ remains the recorded native force metric, not energy or a safety guarantee. These qualifications narrow the supported conclusions without changing the original presentation or any experimental result.
