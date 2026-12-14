# Original implementation

This directory preserves the project code behind the experiments. The portable
entry point for a new machine is [`../scripts/reproduce.py`](../scripts/reproduce.py).
It is checked against the archived scientific results. The historical scripts
preserve original paths and hash pins, and are not drop-in launchers from this
new directory layout.

| Location | Role |
|---|---|
| `hab/codesign_hab/finetune.py`, `reward.py` | Warm-start PPO/SAC adapters, before-first-success resource rewards, real transition/update accounting |
| `hab/codesign_hab/local_env.py`, `prepare.py` | Local Open→Pick environment and deterministic panel/specification preparation |
| `hab/codesign_hab/compose.py` | Original whole-chain measured-table selection; retained as a reference, distinct from the later component solver |
| `hab/codesign_hab/evaluate.py`, `worker.py` | Earlier evaluation/orchestration implementation |
| `frozen_evaluation/codesign_hab/` | Statistical-case evaluator snapshot actually used for the final physical evaluation protocol; contains the later handoff telemetry implementation |
| `historical/wp1_*`, `wp2_*`, `wp4_*`, `wp5_*` | Prediction hierarchy, budget surfaces, Close and early fresh-panel analyses |
| `historical/wp8_*` | Exact counterexamples and composition checks |
| `historical/wp9_*` | Component solver, pair-held-out experiment, contract approximation, prospective validation |
| `historical/wp10a_*`, `wp10_speed_*`, `wp11_*` | Pooled candidate catalogue, separate action-dial study and crossing-pair confirmation |
| `historical/evaluation_*` | Fresh-case state/telemetry and accounting helpers |

[`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) identifies source locations and
SHA-256 hashes. Scientific Python sources are byte-identical copies. Historical
training JSON specifications live in [`../configs`](../configs); paths are
normalized and must be resolved before use. Archived operational deadlines do
not authorize or automatically start new jobs.

The first seven policies in the Close experiment are fixed:
Navigate → Open → Navigate → Pick → Navigate → Place → Navigate. Only Close
changes. Original is the released policy at each of those fixed stages.
Navigation arm checks are disabled, so the experiment is explicitly a SetTable
slice. Stages share one simulator and preserve failures and accumulated costs.

No SSH/system-service configuration, simulator assets, pretrained or fine-tuned
weight binaries are required for the offline code. Re-running simulation is a
separate, heavier procedure described in [`../docs/reproduction.md`](../docs/reproduction.md).
