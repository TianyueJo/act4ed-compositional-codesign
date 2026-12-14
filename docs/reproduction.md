# Reproduction levels

The offline package recomputes empirical predictions and selected tables from exported measurements. It does not create robot episodes, retrain policies, or certify a new simulator installation. Simulation and training require additional dependencies, assets, checkpoints, and explicitly bounded execution specifications.

## 1. Offline reproduction: CPU, no simulator assets

From the repository root, using Python3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/reproduce.py --output-dir build/reproduced
```

The package dependencies are NumPy and Matplotlib; SciPy is an optional statistics dependency in [pyproject.toml](../pyproject.toml). This path requires no GPU, PyTorch, Gymnasium, SAPIEN, policy weights, or scene assets. Use a separate environment from simulation: the historical simulator stack constrains NumPy below2, while the offline package has different dependency requirements.

The reproduction command recomputes WP9 E1 M0/K1 predictions, the Close comparison, WP10A empirical composition and frozen selection, WP11 raw counts, and their supported figures. Confidence intervals and hypothesis tests are read from the sealed statistics rather than silently rerunning their bootstrap procedures. Reproducing arithmetic from existing data is not a new independent validation experiment. [data/SOURCES.json](../data/SOURCES.json) records exported-file hashes, original study-relative paths, and provenance normalization.

## 2. Original code and specifications

| Location | Role |
|---|---|
| [implementation/hab](../implementation/hab/) | Eight project modules for preparation, resource rewards, warm-start training, local chaining, evaluation, composition, and workers. |
| [implementation/frozen_evaluation](../implementation/frozen_evaluation/) | The later statistical fresh-case evaluator snapshot, including its external hook contract. This is not interchangeable with the earlier evaluator in `hab`. |
| [implementation/historical](../implementation/historical/) | Original study-specific analysis, panel, driver, and operational scripts. Historical host paths and service assumptions require deliberate adaptation. |
| [configs/original_training_specs](../configs/original_training_specs/) |24 original two-seed training specifications; `${STUDY_ROOT}` is a placeholder to resolve into a new study directory. |

The [implementation manifest](../implementation/SOURCE_MANIFEST.json) identifies source snapshots. Historical coordinators are evidence and implementation references, not portable one-command launchers. Some use source hashes, absolute study paths, host identities, GPU locks, prior files, and immutable runtime plans.

## 3. Simulation and training: additional preparation required

The recorded upstream revisions are:

- MSHAB: `e9ff3d23496d38e4431c8d913e147ffa007f7f72`.
- ManiSkill, `mshab` branch: `17121e3f96e3ee3ed0c03610b17f8bc2864617af`.

Follow the upstream [MSHAB setup and asset instructions](https://github.com/arth-shukla/mshab) at the recorded revision. The audited ManiSkill source declares3.0.0b18 with Gymnasium0.29.1, SAPIEN3.0.0b1, and NumPy<2. A compatible CUDA/PyTorch/rendering environment must be checked independently; installation alone does not establish physics reproducibility.

Obtain the official ReplicaCAD scene assets, SetTable task plans, native TRAIN/VAL spawn banks, and released parent checkpoints **with their matching configurations**. Fine-tuned candidate weights are not bundled. Public-parent weights do not substitute for those candidates, and reproducing them incurs training cost. Check asset redistribution conditions separately; ReplicaCAD carries a noncommercial license. This repository does not relicense upstream assets.

Before running a new arm, resolve every `${STUDY_ROOT}` path, provide its parent checkpoint/configuration and frozen reward-scale data, verify their expected hashes, and create fresh output paths. The two-million target and four-million envelope must not be confused with actual retained training; retain transition/update/retry accounting. An evaluation case additionally needs the complete policy library, exact panel/spawn selections,16 lanes, the pinned external state hooks, and a raw-initialization ledger. The fresh-case evaluator cannot supply these through its standalone command alone.

Use bounded setup checks before new physical work. Preserve native gates, complete failure denominators, and actual state handoffs. The statistical protocol matches scenario metadata and checks within-process policy-loading invariance; it does not promise bitwise repeated trajectories. New simulator runs and fresh policy training are a separate reproduction level from the inexpensive offline command above.
