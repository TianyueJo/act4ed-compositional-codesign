"""Exact reviewed read-only flock receipt and three-site counter primitives."""
import os
from pathlib import Path
BAD_UUID="GPU-28e78787-bb85-6a09-709b-46aeef3757c5"
def require(ok,message):
    if not ok:raise ValueError(message)

def existing_lock_receipt(root, uuid, proc_root=Path("/proc")):
    """Read-only check of inherited flock ownership; never acquires/releases a lock."""
    require(uuid.startswith("GPU-") and uuid != BAD_UUID and "," not in uuid, "One healthy admitted UUID is required")
    expected = (Path(root) / "outputs/queue/gpu_locks" / f"{uuid}.lock").resolve()
    stat = expected.stat()
    ancestry, pid = set(), os.getpid()
    while pid and pid not in ancestry:
        ancestry.add(pid)
        try:
            pid = int((proc_root / str(pid) / "stat").read_text().split()[3])
        except (OSError, ValueError, IndexError):
            break
    fds = []
    for fd in (proc_root / "self/fd").iterdir():
        try:
            if fd.resolve() == expected and os.fstat(int(fd.name)).st_ino == stat.st_ino:
                fds.append(int(fd.name))
        except (OSError, ValueError):
            pass
    require(fds, "No inherited descriptor for the existing study UUID lock")
    for line in (proc_root / "locks").read_text().splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
            continue
        try:
            major, minor, inode = fields[5].split(":")
            matches = (int(major, 16) == os.major(stat.st_dev) and int(minor, 16) == os.minor(stat.st_dev)
                       and int(inode) == stat.st_ino and int(fields[4]) in ancestry)
        except (ValueError, IndexError):
            continue
        if matches:
            return {"lock_path": str(expected), "inherited_fds": fds, "lock_owner_pid": int(fields[4]),
                    "ownership": "already-held exclusive flock owned by self/ancestor; no lock mutation"}
    raise ValueError("No existing exclusive UUID flock owned by this process ancestry")

class RawPhysicsCounter:
    """Trace only pinned Python call sites; underlying native calls are unchanged."""
    def __init__(self, sites, n, costs, save, cap):
        self.sites = {str(Path(k).resolve()): set(v) for k, v in sites.items()}
        self.n, self.costs, self.save, self.cap = n, costs, save, cap
        self.pending = {}
        self.phase = "construction"

    def global_trace(self, frame, event, arg):
        if event == "call" and frame.f_code.co_filename in self.sites:
            return self.local_trace
        return None

    def local_trace(self, frame, event, arg):
        key = id(frame)
        if key in self.pending and event in {"line", "return", "exception"}:
            phase, site = self.pending.pop(key)
            if event != "exception":
                self.costs["raw_physics_lane_steps_confirmed"] += self.n
                self.costs["raw_physics_by_phase"][phase]["confirmed"] += self.n
            else:
                self.costs.setdefault("raw_physics_call_exceptions", []).append({"site": site, "error": repr(arg[1])})
            self.save()
        if event == "line" and frame.f_lineno in self.sites.get(frame.f_code.co_filename, set()):
            require(self.costs["raw_physics_lane_steps_reserved"] + self.n <= self.cap, "Raw physics diagnostic cap reached")
            phase = self.phase
            self.costs["raw_physics_lane_steps_reserved"] += self.n
            row = self.costs["raw_physics_by_phase"].setdefault(phase, {"reserved": 0, "confirmed": 0})
            row["reserved"] += self.n
            site = f"{frame.f_code.co_filename}:{frame.f_lineno}"
            self.costs.setdefault("raw_physics_calls_by_site", {})[site] = self.costs.get("raw_physics_calls_by_site", {}).get(site, 0) + 1
            self.pending[key] = (phase, site)
            self.save()
        return self.local_trace
