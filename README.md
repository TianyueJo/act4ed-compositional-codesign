# Compositional Co-Design of Multi-Skill Robot Systems

**ACT4ED final course project — Tianyue Zhou, December 2026.**

Can measurements of individual robot skills help us choose a complete system
under different time and contact budgets? A skill that performs well alone may
leave a poor state for the next skill. We study what a component description must
retain to support composition and budget-aware policy selection.

[Presentation PDF](presentation/final_presentation.pdf) ·
[Original slides](presentation/final_presentation.pptx) ·
[Model and short proofs](docs/model.md) ·
[Experiment details](docs/experiments.md) ·
[Reproduction](docs/reproduction.md)

## Problem and method

We use **robotics simulation**, a drawer-and-bowl slice of ManiSkill-HAB SetTable
with the Fetch robot. Open → Pick runs in one physical simulation without a reset
at handoff. A second, eight-stage system fixes the first seven skills and chooses
only its final Close policy. This is not a reproduction of the full benchmark.

Public policies are warm-started with three reward variants: **Continue** retains
the original reward; **Fast** penalizes unfinished steps; **Gentle** penalizes
normalized contact before first success. Labels name training objectives, not
guaranteed behavior. Two fine-tuning seeds plus the public original give seven
candidates per skill and 49 Open–Pick designs. Each fine-tuning arm initially
targeted about 2M transitions; actual local receipts are in `configs/`.
The seeds share the same pretrained parent; they are not independent pretraining
replicates.

For a fixed initial-state distribution and design, the objective is

$$q_\pi(D,C_{\max})=\Pr[\text{native success}\ \land\ T\le D\ \land\ C\le C_{\max}].$$

Time is control steps; contact is the cumulative robot-force-sum metric, **not
energy, damage, or a certified safety limit**. Failures remain in the denominator
and keep the resources already spent.

* **Category theory:** state spaces are objects; fixed skills are stochastic
  kernels with resource consumption and absorbing failure. Kleisli composition
  propagates handoff states and adds resources; identities and associativity are
  checked with exact finite examples.
* **Co-design:** functionality is a required outcome/reliability; resources are
  time/contact budgets. Feasibility is monotone, and queries return a design or a
  Pareto antichain of minimal budgets. Stand-alone average descriptions generally
  lose composition information; uniform conditional contracts give conservative
  product bounds without an independence assumption.
* **Empirical solver:** M0 uses native, stand-alone component samples; K1 uses
  stage samples from real skill chains. Empirical convolution predicts joint
  budget-success probabilities. Prospective choices are frozen before new
  validation execution; the Close comparison is retrospective. K1 pools
  downstream samples after successful upstream handoffs, retaining downstream
  failures and upstream failure mass. It is not an online state-dependent router
  or a trained neural predictor. The small libraries are enumerated in the model.

## Main results

| Test | Result | What it supports |
|---|---|---|
| Four-fold pair-held-out Open–Pick prediction | M0 → K1 grid MAE: **0.1053 → 0.0436**, **0.0927 → 0.0416** | Chain-derived measurements improved this offline prediction test; all 16 combinations had already been measured. |
| Fixed-prefix Close selection | K1 matched the empirical validation best at **6/6** budgets; native models at **3/6** | A useful **retrospective** selection example, not a new blind test. |
| Prospective Open–Pick routing, seed 7000 | At D=106/C≈6041, both M0 and K1 chose Gentle Open → Continue Pick: **38/64**, Original **29/64** | A local +14.1 percentage-point gain, pointwise scene-cluster interval [4.5, 23.8]. |
| Same prospective study, tight budget | K1 **3/64**, Original **11/64** at D=93/C≈4512 | Selection is not consistently beneficial. |
| Unmeasured cross-seed pairs in the 49-design library | K1−M0 MAE **+0.0631**, interval [−0.0345, 0.1091] | The larger-library test did **not** establish a K1 prediction advantage. |
| New 128-start confirmation of a crossing pair | Fast→Fast ahead by **6.25 pp** when tight; Gentle→Gentle ahead by **7.03 pp** when loose | Expected directions, but **neither confirmed**: Holm-adjusted p=0.1467. |

![Recomputed pair-held-out errors](results/figures/prediction_mae.png)

The contribution is a precise composition model and an empirical investigation
of its information requirements. We do **not** establish reliable global
optimality, certified contracts, long-chain search scalability, or reduced total
measurement cost. New initializations come from familiar scene families, not
scene OOD. Budget queries are correlated. See the short
[presentation clarifications](docs/presentation_notes.md), which resolve several
overstatements in the original slides without changing the historical results.

## Reproduce locally — no GPU or assets

Python 3.11+ is recommended. From a clean clone:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/reproduce.py --output-dir build/reproduced
```

This verifies evidence hashes, recomputes M0/K1 predictions, checks saved choices
and raw budget counts, and regenerates figures plus `summary.json`. Historical
confidence intervals and hypothesis tests are read unchanged; no simulator,
policy inference, RL updates, or new statistical testing is run.

| Directory | Contents |
|---|---|
| [`src/skill_codesign`](src/skill_codesign) | Portable empirical composition, exact finite theory examples, reproduction CLI |
| [`implementation`](implementation/README.md) | Original fine-tuning/reward/environment/evaluation code and historical analysis sources |
| [`configs`](configs) | Original training specifications, with machine-root paths normalized; local cost receipts |
| [`data`](data/README.md) | Measured stage/episode samples, frozen choices/statistics, schemas and source hashes |
| [`results`](results) | Recomputed figures/summary and selected original evidence reports |
| [`presentation`](presentation) | Submitted PPTX and PDF |

Full GPU simulation additionally needs the pinned upstream code, assets and
checkpoints; see [reproduction boundaries](docs/reproduction.md). Heavy model
weights and licensed scene assets are not bundled. Next steps are a genuinely
prospective unmeasured-combination selection test, better time-tail models, and
interfaces that permit sound pruning in longer chains.

## Sources and attribution

Built on [ManiSkill-HAB](https://github.com/arth-shukla/mshab) and
[ManiSkill](https://github.com/haosulab/ManiSkill). Theory draws on Censi,
*A Mathematical Theory of Co-Design*; Giry, *A Categorical Approach to Probability
Theory*; and Fritz, *A Synthetic Approach to Markov Kernels*. See
[third-party notices](THIRD_PARTY.md) for pins, checkpoint and asset attribution.
The MIT license covers this project's implementation, subject to those notices.
