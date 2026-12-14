# Attribution and redistribution scope

## Benchmark and upstream implementation

* **ManiSkill-HAB / MS-HAB**: Arthur Shukla and collaborators,
  <https://github.com/arth-shukla/mshab>, pinned to
  `e9ff3d23496d38e4431c8d913e147ffa007f7f72`. Its project metadata declares MIT;
  the pinned checkout did not contain a separate LICENSE text. This repository
  ships the project's added `codesign_hab` implementation, not a full upstream
  clone. Install the upstream dependency separately. Warm-start and policy-loading
  adapters call the official PPO/SAC learner and policy implementations.
* **ManiSkill**: <https://github.com/haosulab/ManiSkill>, Apache-2.0, study commit
  `17121e3f96e3ee3ed0c03610b17f8bc2864617af`. Environment separation is documented in
  [reproduction.md](docs/reproduction.md). No full simulator source is vendored.
* **Public checkpoints**: <https://huggingface.co/arth-shukla/mshab_checkpoints>.
  The original policies and their use in this course project are attributed to
  the benchmark authors. Model binaries are not distributed in this repository.
* **ReplicaCAD**: scene assets carry their own CC BY-NC 4.0 terms in the local
  dataset distribution. ReplicaCAD/ReplicaCADRearrange/YCB assets and spawn
  binaries are not included here. Dataset download/use must follow the official
  benchmark's instructions and the applicable asset licenses.

The submitted slides contain benchmark screenshots and credit ManiSkill-HAB.
Those screenshots and any third-party material retain their original rights;
the project MIT license does not relicense them or the underlying assets.
The supplied numerical episode/stage measurements are course-project outputs;
scene names and episode identifiers are metadata, not redistributed 3D assets.

## Mathematical background

* Andrea Censi, *A Mathematical Theory of Co-Design* (2015):
  <https://arxiv.org/abs/1512.08055>.
* Michèle Giry, *A Categorical Approach to Probability Theory* (1982).
* Tobias Fritz, *A Synthetic Approach to Markov Kernels, Conditional Independence
  and Theorems on Sufficient Statistics* (2020):
  <https://arxiv.org/abs/1908.07021>.
* Albert Benveniste and collaborators, *Contracts for System Design* (2018).

The exact finite examples and proofs in this course project are explanations
and executable checks of this framework, not claims to invent these theories.

## What the top-level license covers

`LICENSE` covers the project's own implementation and explanatory text.
Third-party dependencies, public policy weights, benchmark imagery, and scene
assets remain subject to their original terms. Bibliographic attribution does
not imply that upstream authors endorse these empirical conclusions.
