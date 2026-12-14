# Compositional Co-Design of Multi-Skill Robot Systems

**ACT4ED final course project — Tianyue Zhou, December 2026.**

How can we combine robot skills to meet different time and contact budgets?
A good individual policy may leave a difficult starting state for the next
skill. We model these handoffs and use component measurements to select
complete policy combinations.

[Presentation PDF](presentation/final_presentation.pdf) ·
[Slides](presentation/final_presentation.pptx) ·
[Model and proofs](docs/model.md) ·
[Experiments](docs/experiments.md) ·
[Reproduction](docs/reproduction.md)

## Problem and method

We study drawer-and-bowl tasks in **ManiSkill-HAB SetTable**, using a simulated
Fetch robot. In **Open → Pick**, the actual scene state passes between skills.
A second, eight-stage task fixes the first seven stages and varies **Close**.

Starting from released policies, we fine-tune three reward variants:
**Continue** uses the original reward, **Fast** penalizes unfinished steps, and
**Gentle** penalizes contact. Each variant uses two fine-tuning seeds and about
2M transitions per arm. Together with Original, this gives **seven policies per
skill and 49 Open–Pick combinations**.

### Objective: succeed within both budgets

Choose one policy per skill before execution. For Open → Pick, the candidate set
is Π = Π<sub>Open</sub> × Π<sub>Pick</sub>. A run counts when it succeeds **and**
satisfies both resource limits:

![qπ(r) = Prμ(success AND T ≤ D AND C ≤ Cmax), where r = (D, Cmax).](docs/equations/budget_success.svg)

| Symbol | Meaning |
|---|---|
| Π<sub>Open</sub>, Π<sub>Pick</sub> | Candidate policies for each skill. |
| Π, × | All policy combinations; × is the Cartesian product. |
| π ∈ Π | One combination, with one policy per skill. |
| μ, Pr<sub>μ</sub> | Initial-state distribution and probability over runs. |
| T, D | Total control steps and their allowed maximum. |
| C, C<sub>max</sub> | Cumulative robot contact score and its allowed maximum. |
| r = (D, C<sub>max</sub>) | The whole system's resource budgets. |
| success, ∧ | Benchmark task success; ∧ means all conditions hold together. |
| q<sub>π</sub>(r), q̂<sub>π</sub>(r) | Within-budget success probability and its estimate. |
| f = (G, p) | Functionality: acceptable final states G and required probability p. |

Here, G is fixed to benchmark task success. Contact uses the simulator's
cumulative robot-force-sum metric. Failed runs remain in the success-rate
denominator.

**Query 1 — Given budgets, choose a design.**

![π*(r) belongs to argmax over π in Π of qπ(r).](docs/equations/choose_design.svg)

**argmax** finds the highest-scoring combination; **π*(r)** denotes the selected
design. We estimate its score from component measurements, then evaluate it on
validation runs.

**Query 2 — Given reliability p, find minimal budgets.**

![A_p is the Pareto-minimal set of budgets r for which the maximum qπ(r) over candidate designs is at least p.](docs/equations/minimal_budgets.svg)

**max** is the best probability across designs. **Min** keeps the Pareto-minimal
budgets: reducing either resource would require more of the other or lose
feasibility. **A<sub>p</sub>** is this frontier for the required probability **p**.

### How we use Kleisli composition

Execution-state spaces are **objects**. Each fixed skill is a **Kleisli morphism**:
it maps an input state (scene and relevant controller state) to a probability
distribution over resource costs and either a next state or failure.

For Open → Pick, let **K** represent Open and **L** represent Pick. The composed
model passes Open's handoff to Pick. For a successful final state:

![(L star K)(u,z given x) sums K(a,y given x) times L(b,z given y) over handoff states y and resource splits a+b=u.](docs/equations/kleisli_composition.svg)

Here **x**, **y**, and **z** are the initial, handoff, and final states;
**a** and **b** are the two time–contact cost vectors; **u = a + b** is their total.
**Probabilities multiply along a path, costs add, and probabilities sum across
paths.** Failure stops execution and retains costs already spent. Composition
is associative; leaving the state unchanged at zero cost is the identity.

Our solver approximates this composition with empirical skill measurements:

1. **Measure skills.** M0 uses standalone samples. K1 pools downstream samples
   collected after real handoffs, giving a pooled approximation of the
   state-dependent model above.
2. **Compose distributions.** Combine upstream and downstream outcomes and add
   their time and contact costs.
3. **Query and select.** Sum the probability of successful outcomes within each
   budget to obtain q̂<sub>π</sub>(r), then choose a policy combination before
   execution. Repeating these queries gives the co-design budget frontier.

The [model note](docs/model.md) gives the full kernel definitions and composition
laws; [empirical.py](src/skill_codesign/empirical.py) implements the sample-based
composition.

## Main results

### Q1. What must a skill description keep to compose?

**A skill's performance depends on what its predecessor leaves behind.** Fast
Close succeeded **54/64** times alone, versus **2/23** among new runs that reached
Close in the chain. The standalone setup removes the bowl; the chain retains it.

For Open–Pick, four-fold analysis fits component models on 12 combinations and
predicts four held-out combinations. K1 reduced average prediction error:

| Fine-tuning seed | Standalone measurements (M0) | In-system measurements (K1) |
|---|---|---|
| 7000 | 10.5 percentage points | **4.4 percentage points** |
| 7001 | 9.3 percentage points | **4.2 percentage points** |

The improvement was statistically supported in both seeds. This offline analysis
uses measurements from all 16 combinations, with four excluded from each fit.

![Prediction errors from the held-out-combination test](results/figures/prediction_mae.png)

### Q2. Do different requirements need different designs?

**The preferred combination changed with the deadline.** At a fixed contact
limit of approximately 6,041, testing two combinations on 128 new starts gave:

| Time limit | Fast → Fast | Gentle → Gentle | Observed lead |
|---|---|---|---|
| 93 steps | **36/128** successes | 28/128 | Fast: **6.3 percentage points** |
| 106 steps | 59/128 | **68/128** successes | Gentle: **7.0 percentage points** |

Successes satisfy both budgets. These directions repeat the exploratory result;
the evidence remains preliminary (adjusted p-value **0.1467**).

### Q3. Can a solver choose from per-skill models?

**Realistic measurements improved Close policy selection.** With the first seven
stages fixed, K1 selected Gentle, the best measured Close policy, at **6/6
budgets**; M0 matched the best at **3/6**. Its other choices lost 6–9 successes per
64 runs. For example, at 548 steps and contact limit ≈14,791, M0's Original choice
achieved **8/64**, versus Gentle's **17/64**. This is a retrospective comparison.

In a separate Open–Pick test, both models selected **Gentle Open → Continue Pick**
before new validation runs. At 106 steps and contact limit ≈6,041, it achieved
**38/64**, versus Original's **29/64**: **+14.1 percentage points**, with interval
**[4.5, 23.8]** (95% interval).

Results vary across settings: at a tighter budget, K1's choice achieved **3/64**
versus Original's **11/64**; the larger 49-design study found no clear K1 prediction
advantage on previously unmeasured pairs. Full results and analysis are in
[Experiments](docs/experiments.md) and [presentation notes](docs/presentation_notes.md).

## Reproduce locally

Python 3.11+ is recommended. From a clean clone:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/reproduce.py --output-dir build/reproduced
```

This CPU-only workflow verifies data hashes, recomputes predictions and selected
results, and regenerates figures. Recorded statistical intervals are preserved.
For simulator setup, checkpoints, and training, see [Reproduction](docs/reproduction.md).

| Directory | Contents |
|---|---|
| [src/skill_codesign](src/skill_codesign) | Portable composition and selection code |
| [implementation](implementation/README.md) | Original training, evaluation, and analysis code |
| [configs](configs) | Training specifications and cost records |
| [data](data/README.md) | Measurements, frozen choices, and statistics |
| [results](results) | Figures, summaries, and reports |
| [presentation](presentation) | PPTX and PDF |

Next steps: test selection on more unmeasured combinations, improve time-tail
predictions, and extend the interfaces to longer skill chains.

## Sources

Built on [ManiSkill-HAB](https://github.com/arth-shukla/mshab) and
[ManiSkill](https://github.com/haosulab/ManiSkill). Theory follows Censi's
*A Mathematical Theory of Co-Design*, Giry's *A Categorical Approach to Probability
Theory*, and Fritz's *A Synthetic Approach to Markov Kernels*.
See [third-party notices](THIRD_PARTY.md) for versions and attribution.
Project code is released under the MIT license.
