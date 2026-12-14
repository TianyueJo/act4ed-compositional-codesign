"""Disconnect-safe, conservative queue worker for this owned GPU study.

No service starts on import. Each invocation is pinned to one physical GPU and
one immutable host-local queue. Foreign processes are never signalled. A launch
requires explicit production and per-UUID render gates, two idle checks, and a
bounded CUDA smoke. This is an operational scheduler, not a policy selector.

Queue schema: {"tasks":[{"task_id":"...", "argv":["python", ...],
 "cwd":"/absolute/path", "log":"/absolute/log", "expected_done":
 {"path":"/absolute/costs.json","json_conditions":{"status":["completed"]}},
 "transition_category":"train", "timeout_seconds":86400}]}
expected_done may instead be a sentinel filename. Existing partial checkpoint
files alone must not be used as completion sentinels. JSON conditions use dotted
keys and may accept a list of values. Training work is always capped at the
initial target (and --train-target-limit), including all paid retries.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any


DONE = {"completed", "failed_exhausted", "blocked_budget", "invalid"}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def owned(path: Path, root: Path) -> Path:
    result = path.resolve()
    if result != root and root not in result.parents:
        raise ValueError(f"Mutable path must remain under owned root: {result}")
    return result


@contextlib.contextmanager
def lock_file(path: Path, blocking: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield stream
    finally:
        stream.close()


def command_csv(argv: list[str]) -> list[list[str]]:
    out = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=15)
    return [[value.strip() for value in row] for row in csv.reader(io.StringIO(out.stdout)) if row]


def gpu_snapshot(index: int) -> dict[str, Any]:
    rows = command_csv(["nvidia-smi", f"--id={index}",
                        "--query-gpu=index,uuid,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"])
    if len(rows) != 1:
        raise RuntimeError(f"Expected one physical GPU for index {index}")
    physical, uuid, memory, utilization = rows[0]
    apps = command_csv(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                        "--format=csv,noheader,nounits"])
    processes = [{"pid": int(row[1]), "name": row[2], "memory_mib": row[3]}
                 for row in apps if row[0] == uuid]
    return {"index": int(physical), "uuid": uuid, "memory_mib": int(memory),
            "utilization_percent": int(utilization), "processes": processes,
            "observed_utc": now()}


def idle(snapshot: dict[str, Any]) -> bool:
    return (not snapshot["processes"] and snapshot["memory_mib"] < 256
            and snapshot["utilization_percent"] < 5)


def gate_ok(path: Path, gpu: dict[str, Any] | None = None) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing gate {path}"
    try:
        value = read_json(path)
    except (OSError, ValueError) as error:
        return False, f"invalid gate: {error}"
    if gpu is None:
        return (value.get("production_ready") is True,
                "production_ready must be explicitly true")
    valid = (value.get("status") == "PASS" and value.get("render_passed") is True
             and value.get("gpu_uuid") == gpu["uuid"])
    return valid, "health gate requires PASS, render_passed=true, and this physical gpu_uuid"


def completion(task: dict[str, Any]) -> tuple[bool, str]:
    expected = task["expected_done"]
    if isinstance(expected, str):
        path = Path(expected)
        return path.is_file(), f"sentinel {path}"
    path = Path(expected["path"])
    if not path.is_file():
        return False, f"missing expected output {path}"
    try:
        value = read_json(path)
        for dotted, expected_value in expected.get("json_conditions", {}).items():
            found: Any = value
            for key in dotted.split("."):
                found = found[key]
            accepted = expected_value if isinstance(expected_value, list) else [expected_value]
            if found not in accepted:
                return False, f"completion condition {dotted}={found!r} not in {accepted!r}"
        return True, "expected output conditions passed"
    except (OSError, ValueError, KeyError, TypeError) as error:
        return False, f"invalid completion output: {error}"


def task_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode()).hexdigest()[:24]


def load_queue(path: Path, root: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    value = json.loads(raw)
    tasks = value["tasks"]
    seen = set()
    for task in tasks:
        tid = str(task["task_id"])
        if tid in seen:
            raise ValueError(f"Duplicate task ID {tid}")
        seen.add(tid)
        if not isinstance(task["argv"], list) or not task["argv"]:
            raise ValueError("argv must be a nonempty list; shell command strings are prohibited")
        if not all(isinstance(x, str) for x in task["argv"]):
            raise ValueError("Every argv entry must be a string")
        if not Path(task["cwd"]).is_absolute():
            raise ValueError("cwd must be absolute")
        owned(Path(task["log"]), root)
        if task.get("transition_category") not in {"train", "calibration", "development", "final", "engineering", "offline"}:
            raise ValueError("A declared transition_category is required")
        if float(task.get("timeout_seconds", 86400)) <= 0:
            raise ValueError("Task timeout must be positive")
        if "expected_done" not in task:
            raise ValueError("An explicit completion sentinel/condition is required")
    return tasks, hashlib.sha256(raw).hexdigest()


def task_spec(task: dict[str, Any]) -> tuple[Path | None, dict[str, Any] | None]:
    argv = task["argv"]
    if "codesign_hab.finetune" not in argv:
        return None, None
    index = argv.index("--spec")
    path = Path(argv[index + 1]).resolve()
    return path, read_json(path)


def counters_for(spec: dict[str, Any] | None) -> dict[str, Any]:
    if spec is None:
        return {}
    path = Path(spec["output_dir"]) / "costs.json"
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def process_alive(pid: int, start_ticks: str | None = None) -> bool:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return fields[2] != "Z" and (start_ticks is None or fields[21] == start_ticks)
    except (OSError, IndexError):
        return False


def own_group(pid: int, group: int) -> bool:
    try:
        return os.getpgid(pid) == group
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


class Worker:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = args.root.resolve()
        self.state_root = owned(self.root / "outputs/queue", self.root)
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.tasks, self.queue_sha = load_queue(args.queue.resolve(), self.root)
        self.status_path = self.state_root / f"worker_gpu{args.gpu_index}.json"
        self.stop_requested = False
        self.started = time.monotonic()
        self.events_path = self.state_root / f"events_gpu{args.gpu_index}.jsonl"
        self.child: subprocess.Popen | None = None

    def event(self, status: str, **fields: Any) -> None:
        record = {"time": now(), "host": socket.gethostname(),
                  "gpu_index": self.args.gpu_index, "worker_pid": os.getpid(),
                  "queue_sha256": self.queue_sha, "status": status, **fields}
        atomic_json(self.status_path, record)
        with self.events_path.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def task_state_path(self, task: dict[str, Any]) -> Path:
        return self.state_root / "tasks" / f"{task_key(task['task_id'])}.json"

    def state(self, task: dict[str, Any]) -> dict[str, Any]:
        path = self.task_state_path(task)
        return read_json(path) if path.exists() else {
            "task_id": task["task_id"], "status": "pending", "attempts": [],
            "queue_sha256": self.queue_sha}

    def write_state(self, task: dict[str, Any], state: dict[str, Any]) -> None:
        state["updated_utc"] = now()
        atomic_json(self.task_state_path(task), state)

    def all_finished(self) -> bool:
        return all(self.state(task).get("status") in DONE for task in self.tasks)

    def wait(self, seconds: float | None = None) -> None:
        until = time.monotonic() + (self.args.poll_seconds if seconds is None else seconds)
        while not self.stop_requested and time.monotonic() < until:
            time.sleep(min(1, max(0, until - time.monotonic())))

    def cuda_smoke(self, snapshot: dict[str, Any]) -> tuple[bool, str]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=snapshot["uuid"], PYTHONNOUSERSITE="1")
        script = ("import torch; x=torch.arange(256,device='cuda',dtype=torch.float32).reshape(16,16);"
                  " y=x@x.T; torch.cuda.synchronize(); assert y.sum().item()==66672640.0; print('PASS')")
        try:
            result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True,
                                    text=True, timeout=45, check=False)
            return result.returncode == 0 and "PASS" in result.stdout, (result.stdout + result.stderr)[-4000:]
        except subprocess.TimeoutExpired:
            return False, "CUDA smoke exceeded 45 seconds; no environment transitions"

    def claim(self, gpu: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        with lock_file(self.state_root / "claims.lock"):
            for task in self.tasks:
                state = self.state(task)
                if state.get("queue_sha256") != self.queue_sha:
                    raise RuntimeError("Task state belongs to a different immutable queue")
                if state.get("status") in DONE:
                    continue
                previous_owner = state.get("owner_pid")
                if (state.get("status") in {"claimed", "launching", "running"}
                        and previous_owner
                        and process_alive(int(previous_owner), state.get("owner_start_ticks"))):
                    continue
                previous_pid = state.get("child_pid")
                if previous_pid and process_alive(int(previous_pid), state.get("child_start_ticks")):
                    continue
                if state["attempts"] and completion(task)[0]:
                    state.update(status="completed", recovered_from_expected_output=True,
                                 recovery_note="Previous process exited while worker was absent; declared completion evidence passed; exit code may be unavailable")
                    self.write_state(task, state)
                    continue
                if len(state["attempts"]) >= self.args.max_attempts:
                    state["status"] = "failed_exhausted"
                    self.write_state(task, state)
                    continue
                state.update(status="claimed", gpu_uuid=gpu["uuid"],
                             gpu_index=gpu["index"], owner_pid=os.getpid(),
                             owner_start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
                             claimed_utc=now(), child_pid=None, child_start_ticks=None)
                # A dead claiming worker may have held a reservation before its
                # child launched; takeover is safe because no live child exists.
                self.write_state(task, state)
                return task, state
        return None

    def resolved_argv(self, task: dict[str, Any], state: dict[str, Any]) -> tuple[list[str], dict[str, Any] | None]:
        argv = list(task["argv"])
        _, spec = task_spec(task)
        if task["transition_category"] == "train" and spec is None:
            raise ValueError("Train-category work must use the metered codesign_hab.finetune adapter")
        if spec is not None:
            if spec.get("production_ready") is not True or spec.get("force_scale_status") != "FROZEN":
                raise ValueError("Fine-tuning spec is still blocked on frozen reward scales")
            owned(Path(spec["output_dir"]), self.root)
            limit = min(int(spec["initial_train_target"]), int(spec["train_cap"]),
                        self.args.train_target_limit)
            if "--target-transitions" in argv:
                target = int(argv[argv.index("--target-transitions") + 1])
                if target > limit:
                    raise ValueError("Requested training exceeds the admitted initial-stage target")
            else:
                target = limit
                argv.extend(["--target-transitions", str(target)])
            counters = counters_for(spec)
            if counters and "--resume" not in argv:
                argv.append("--resume")
            if int(counters.get("train_transitions_reserved", 0)) >= target:
                raise RuntimeError("PAID_BUDGET_REACHED: do not reset or add training for a retry")
            state["training_target"] = target
        elif state["attempts"] and task.get("transition_category") != "offline":
            # Evaluation must implement persistent counters before being retried.
            if task.get("resume_flag"):
                if task["resume_flag"] not in argv:
                    argv.append(task["resume_flag"])
            elif not task.get("retry_safe", False):
                raise ValueError("Physical evaluation retries require durable metering/resume support")
        return argv, spec

    def terminate_child(self, reason: str) -> None:
        child = self.child
        if child is None or child.poll() is not None:
            return
        self.event("stopping_owned_child", child_pid=child.pid, reason=reason)
        # Only the newly created owned session is signalled; never foreign PIDs.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=self.args.shutdown_grace_seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            child.wait(timeout=15)

    def execute(self, task: dict[str, Any], state: dict[str, Any],
                gpu: dict[str, Any], gpu_lock) -> None:
        try:
            argv, spec = self.resolved_argv(task, state)
        except (ValueError, RuntimeError, KeyError) as error:
            state.update(status="blocked_budget" if "PAID_BUDGET_REACHED" in str(error) else "invalid",
                         reason=str(error))
            self.write_state(task, state)
            self.event(state["status"], task_id=task["task_id"], reason=str(error))
            return
        attempt_no = len(state["attempts"]) + 1
        prior_elapsed = sum(float(a.get("elapsed_seconds", 0)) for a in state["attempts"])
        if prior_elapsed >= float(task.get("timeout_seconds", 86400)):
            state.update(status="failed_exhausted", reason="Cumulative task wall allowance spent; retries do not reset it")
            self.write_state(task, state)
            self.event("failed_exhausted", task_id=task["task_id"], reason=state["reason"])
            return
        attempt = {"attempt": attempt_no, "started_utc": now(), "argv": argv,
                   "gpu_uuid": gpu["uuid"], "costs_before": counters_for(spec)}
        state["attempts"].append(attempt)
        state["status"] = "launching"
        self.write_state(task, state)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], PYTHONNOUSERSITE="1")
        log = owned(Path(task["log"]), self.root)
        log.parent.mkdir(parents=True, exist_ok=True)
        attempt_started = time.monotonic()
        reason = None
        try:
            with log.open("ab", buffering=0) as stream:
                stream.write(("\n" + json.dumps({"worker_attempt": attempt_no, "time": now(), "argv": argv}) + "\n").encode())
                self.child = subprocess.Popen(argv, cwd=task["cwd"], env=env,
                                              stdout=stream, stderr=subprocess.STDOUT,
                                              start_new_session=True, pass_fds=(gpu_lock.fileno(),))
                state["child_pid"] = self.child.pid
                try:
                    state["child_start_ticks"] = Path(f"/proc/{self.child.pid}/stat").read_text().split()[21]
                except OSError:
                    state["child_start_ticks"] = None
                state["status"] = "running"
                self.write_state(task, state)
                while self.child.poll() is None:
                    elapsed = time.monotonic() - attempt_started
                    attempt["elapsed_seconds"] = elapsed
                    state["total_elapsed_seconds"] = prior_elapsed + elapsed
                    self.write_state(task, state)
                    self.event("running", task_id=task["task_id"], child_pid=self.child.pid,
                               attempt=attempt_no, elapsed_seconds=elapsed,
                               transition_category=task["transition_category"], costs=counters_for(spec))
                    if self.stop_requested:
                        reason = "worker stop request"
                    elif time.monotonic() - self.started >= self.args.wall_seconds:
                        reason = "worker wall deadline"
                    elif prior_elapsed + elapsed > float(task.get("timeout_seconds", 86400)):
                        reason = "task timeout; original physical cap remains unchanged"
                    else:
                        observed = gpu_snapshot(self.args.gpu_index)
                        foreign = [p for p in observed["processes"] if not own_group(p["pid"], self.child.pid)]
                        if foreign:
                            reason = f"foreign GPU workload appeared; yield owned work: {foreign}"
                    if reason:
                        self.terminate_child(reason)
                        break
                    self.wait()
                returncode = self.child.wait()
        except BaseException as error:
            reason = repr(error)
            self.terminate_child(reason)
            returncode = self.child.returncode if self.child is not None else None
        good, expected_reason = completion(task)
        attempt.update(ended_utc=now(), elapsed_seconds=time.monotonic() - attempt_started,
                       returncode=returncode, stop_reason=reason, expected_done=good,
                       expected_done_reason=expected_reason, costs_after=counters_for(spec))
        state["total_elapsed_seconds"] = prior_elapsed + attempt["elapsed_seconds"]
        state["child_pid"] = None
        state["child_start_ticks"] = None
        if returncode == 0 and good:
            state["status"] = "completed"
        else:
            state["status"] = "failed_exhausted" if len(state["attempts"]) >= self.args.max_attempts else "retry_pending"
        self.write_state(task, state)
        self.event(state["status"], task_id=task["task_id"], attempt=attempt_no,
                   returncode=returncode, reason=reason, expected_done=good)
        self.child = None

    def run(self) -> int:
        self.event("starting")
        while not self.stop_requested and time.monotonic() - self.started < self.args.wall_seconds:
            if hashlib.sha256(self.args.queue.read_bytes()).hexdigest() != self.queue_sha:
                raise RuntimeError("Immutable queue changed during execution")
            if self.all_finished():
                self.event("queue_finished", task_statuses={t["task_id"]: self.state(t)["status"] for t in self.tasks})
                return 0 if all(self.state(t)["status"] == "completed" for t in self.tasks) else 2
            production, reason = gate_ok(self.args.production_gate)
            if not production:
                self.event("waiting_production_gate", reason=reason)
                self.wait()
                continue
            gpu = gpu_snapshot(self.args.gpu_index)
            health, reason = gate_ok(self.args.health_gate, gpu)
            if not health:
                self.event("waiting_health_gate", gpu=gpu, reason=reason)
                self.wait()
                continue
            gpu_lock_path = self.state_root / "gpu_locks" / f"{gpu['uuid']}.lock"
            try:
                with lock_file(gpu_lock_path, blocking=False) as gpu_lock:
                    if not idle(gpu):
                        self.event("waiting_foreign_work", gpu=gpu)
                        self.wait()
                        continue
                    self.wait(self.args.stable_seconds)
                    second = gpu_snapshot(self.args.gpu_index)
                    if self.stop_requested or not idle(second) or second["uuid"] != gpu["uuid"]:
                        self.event("idle_not_stable", gpu=second)
                        continue
                    passed, detail = self.cuda_smoke(gpu)
                    if not passed:
                        self.event("cuda_health_failed", gpu=gpu, detail=detail)
                        self.wait()
                        continue
                    # Recheck after smoke exited and before a task reservation.
                    third = gpu_snapshot(self.args.gpu_index)
                    if not idle(third):
                        self.event("waiting_foreign_work", gpu=third)
                        self.wait()
                        continue
                    claim = self.claim(gpu)
                    if claim is None:
                        self.event("waiting_other_owned_tasks")
                        self.wait()
                        continue
                    self.execute(*claim, gpu, gpu_lock)
            except BlockingIOError:
                self.event("waiting_owned_gpu_lock", gpu_uuid=gpu["uuid"])
                self.wait()
        self.terminate_child("worker exit")
        self.event("stopped", reason="signal" if self.stop_requested else "wall deadline")
        return 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, required=True)
    parser.add_argument("--production-gate", type=Path, required=True,
                        help='JSON containing {"production_ready":true}')
    parser.add_argument("--health-gate", type=Path, required=True,
                        help='JSON containing {"status":"PASS","render_passed":true,"gpu_uuid":"GPU-..."}')
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--stable-seconds", type=float, default=5)
    parser.add_argument("--shutdown-grace-seconds", type=float, default=60)
    parser.add_argument("--wall-seconds", type=float, default=48 * 3600)
    parser.add_argument("--train-target-limit", type=int, default=2_000_000)
    args = parser.parse_args()
    if not 1 <= args.max_attempts <= 3:
        parser.error("max-attempts must be between1and3")
    if min(args.poll_seconds, args.stable_seconds, args.shutdown_grace_seconds, args.wall_seconds) <= 0:
        parser.error("All wait and wall-time settings must be positive")
    worker = Worker(args)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda _s, _f: setattr(worker, "stop_requested", True))
    try:
        raise SystemExit(worker.run())
    finally:
        worker.terminate_child("worker finalizer")


if __name__ == "__main__":
    main()
