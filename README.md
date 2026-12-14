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

### Objective: finish successfully within both budgets

As in the slides, we choose one policy for each skill before execution. For
Open → Pick, the candidate combinations form
Π = Π<sub>Open</sub> × Π<sub>Pick</sub>. We score each combination by
the probability that **the same run succeeds, finishes on time, and stays within
the contact limit**:

![qπ(r) = Prμ(success AND T ≤ D AND C ≤ Cmax), where r = (D, Cmax).](docs/equations/budget_success.svg)

| Symbol | Meaning |
|---|---|
| Π<sub>Open</sub>, Π<sub>Pick</sub> | Available Open and Pick policies. |
| Π and × | All candidate combinations; the Cartesian product pairs every Open policy with every Pick policy. Seven of each give 49 combinations. |
| π ∈ Π | One complete design: a fixed choice of one policy per skill. Here, π denotes the combination, rather than one neural network. |
| μ and Pr<sub>μ</sub> | The distribution of starting scenes/states, and probability over runs started from that distribution, including execution randomness. |
| T and D | The run's total number of control steps, and the maximum allowed number of steps. |
| C and C<sub>max</sub> | The run's total contact score, and the maximum allowed contact score. Contact is the cumulative robot-force-sum metric, **not energy, damage, or a certified safety limit**. |
| r = (D, C<sub>max</sub>) | The system's time and contact budgets, shared across all stages. |
| success and ∧ | Success uses the benchmark's original task criterion; ∧ means **all** conditions must hold on the same run. |
| q<sub>π</sub>(r) | The probability that design π succeeds within both budgets; between 0 and 1. The subscript identifies the design and the argument identifies the budgets. |

For example, q<sub>π</sub>(r) = 0.6 means that 60% of runs meet **all three** conditions.
A successful run that exceeds either budget does not count. Failures remain in
the denominator and keep the resources already spent.

The slides pose two queries:

![π*(r) belongs to argmax over π in Π of qπ(r).](docs/equations/choose_design.svg)

**Given budgets, choose a design.** **argmax** returns the
combination(s) with the highest success probability within those budgets;
π*(r) is a chosen maximizer. In experiments, the solver uses estimates
q̂<sub>π</sub>(r) computed from component measurements, then checks its choice on
validation runs.

![A_p is the Pareto-minimal set of budgets r for which the maximum qπ(r) over candidate designs is at least p.](docs/equations/minimal_budgets.svg)

**Given a success requirement, find minimal budgets.** **p** is the required
probability, such as 0.5. **max** returns the highest probability among candidate
designs; the braces collect budgets where some design reaches p.
**Min** keeps the budgets that cannot be reduced in one resource
without increasing the other or losing feasibility. A<sub>p</sub> is this
Pareto front: several time–contact trade-offs may qualify, rather than one best
budget. In the slides' functionality notation f = (G, p), **G** is the set of
acceptable final states. Our experiments fix G to native task success and vary
the reliability requirement p.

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

The results follow the three questions in slides 11–13. **Native models (M0)**
use measurements of a skill tested alone. **In-system models (K1)** use
measurements taken after the preceding skills actually ran. Both predict the
probability of success within the *whole system's* budgets.

### Q1. What must a skill description keep to compose?

**How a skill performs depends on what the previous skill leaves behind.** For
example, the same Fast Close policy succeeded **54/64** times when tested alone,
but only **2/23** times among runs that reached Close after the real task prefix
on new starts. The standalone
setup removes the bowl; the real chain retains it. These are different input
conditions, so the standalone score does not describe the chain reliably.

In the Open–Pick prediction test, we built component models using 12 combinations
and predicted four excluded combinations, repeating this across four splits.
Using in-system measurements reduced average probability error from **10.5 to
4.4 percentage points** for seed 7000, and **9.3 to 4.2 points** for seed 7001.
An error of four points means the predicted and measured probabilities differ
by four percentage points on average across the test.
The improvement was statistically supported in both seeds. This was an offline
holdout analysis: all 16 combinations had already been measured, so it does not
demonstrate savings from measuring only 12.

![Recomputed pair-held-out errors](results/figures/prediction_mae.png)

### Q2. Do different requirements need different designs?

**A faster combination can be preferable under a tight deadline, while a gentler
combination can be preferable when more time is available.** With the same
contact limit of approximately 6,041, a fixed pair was tested on 128 new starts:

| Time limit | Fast Open → Fast Pick | Gentle Open → Gentle Pick | Observed lead |
|---|---|---|---|
| 93 control steps | **36/128** within-budget successes | 28/128 | Fast→Fast: **6.3 percentage points** |
| 106 control steps | 59/128 | **68/128** within-budget successes | Gentle→Gentle: **7.0 percentage points** |

These directions agree with the earlier exploratory results in the slides.
However, **neither difference passed the prespecified statistical test**
(adjusted p-value 0.1467). This is suggestive evidence of a time–contact trade-off,
not a confirmed budget-dependent advantage.

### Q3. Can a solver choose from per-skill models?

**In the Close example, realistic component measurements helped the model choose
the better final policy.** We fixed the preceding seven stages, predicted the
whole-chain score for each of four Close policies, and selected the highest
prediction. In-system models selected Gentle, the best measured candidate, at
**all six budgets**. Standalone models matched the best at **three of six**;
their other choices lost 6–9 within-budget successes out of 64 runs. For example,
at 548 steps and a contact limit of about 14,791, their Original choice achieved
**8/64**, compared with Gentle's **17/64**. This comparison is **retrospective**:
the validation outcomes had already been inspected.

In a separate test, choices were frozen **before running new validation trials**.
At 106 steps and contact limit ≈6,041, both models selected Gentle Open → Continue
Pick: **38/64** within-budget successes versus **29/64** for Original, a gain of **14.1 percentage
points** (pointwise interval: 4.5–23.8). This supports that selected combination;
both models chose it, so it does not establish an advantage of K1 over M0.

**The benefit is not universal.** At a tighter budget, K1's selected combination
achieved **3/64**, versus Original's **11/64**. On three previously unmeasured
combinations from the larger 49-design library, K1 did not establish a prediction
advantage. The project demonstrates useful composition and selection examples,
but does not establish reliable global optimality or reduced total measurement
cost. New starts use familiar scene families, rather than unseen scenes. See
[experiment details](docs/experiments.md) and
[presentation clarifications](docs/presentation_notes.md) for the full evidence
and its limits.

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
