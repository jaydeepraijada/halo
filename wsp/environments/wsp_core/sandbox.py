"""Execute an untrusted weight program against a frozen student checkpoint.

Defences (brief §9):
  * subprocess, isolated interpreter (-I), scrubbed env (no HF/W&B/cloud tokens)
  * no network: `unshare -rn` on Linux when available + audit hook blocking sockets
  * no gradients / optimizers (pure-WSP rule), no process spawning, no writes
    outside the sandbox dir, no reads of private/hidden-eval paths
  * CPU-time, file-size and open-file rlimits; wall-clock timeout
  * input checkpoint hashed before and after (read-only by contract)
  * output validated: same tensor names/shapes/dtypes, finite values
This is a strong *process* sandbox, not a VM. For adversarial settings run it inside
a container with no network and only the sandbox dir mounted (docs/WSP_ENV.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

BOOTSTRAP = Path(__file__).with_name("_bootstrap.py")
DEFAULT_BLOCKED_IMPORTS = [
    "trl", "accelerate", "deepspeed", "lightning", "pytorch_lightning", "peft.tuners.lora.model_training",
    "requests", "httpx", "urllib3", "aiohttp", "huggingface_hub", "wandb", "ctypes",
]
SAFE_ENV_KEYS = ["PATH", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "TORCH_CUDA_ARCH_LIST",
                 "TRITON_PTXAS_PATH", "PYTHONHASHSEED", "OMP_NUM_THREADS", "VIRTUAL_ENV"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SandboxConfig:
    timeout_s: float = 300
    cpu_seconds: int = 600
    max_output_bytes: int = 64 * 2**30
    max_open_files: int = 256
    allow_gradients: bool = False          # True only for the "WSP + gradient" ablation
    allow_new_tensors: bool = False
    blocked_imports: list[str] = field(default_factory=lambda: list(DEFAULT_BLOCKED_IMPORTS))
    read_deny: list[str] = field(default_factory=lambda: ["~/.wsp_private"])
    use_unshare: bool = True               # Linux: drop network namespace
    python: str = sys.executable
    gpu: bool = False                      # expose CUDA_VISIBLE_DEVICES
    # Read-only helper modules (e.g. a pure-torch student forward for probes) copied into the
    # sandbox and importable by the program by file stem. Empty = original behaviour.
    helper_modules: list[str] = field(default_factory=list)
    # Read-only run (agentic episodes): what the program prints is the result; its return value is ignored, nothing
    # is validated or saved. Same process, same audit hook, same limits as a normal run.
    probe: bool = False


@dataclass
class SandboxResult:
    status: str            # ok | error | invalid | violation | timeout | tampered
    error: str | None
    out_path: str | None
    runtime_s: float
    input_sha256: str
    output_sha256: str | None
    program_sha256: str
    violations: list[str]
    stderr_tail: str
    stdout_tail: str = ""   # last 20k characters the program printed (the observation of a probe run)

    def to_dict(self):
        return asdict(self)


def _unshare_prefix() -> list[str]:
    if sys.platform != "linux" or shutil.which("unshare") is None:
        return []
    try:
        r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
        return ["unshare", "-rn"] if r.returncode == 0 else []
    except Exception:
        return []


def run_program(program_path: Path, weights_path: Path, out_dir: Path, knowledge: dict | None = None,
                meta: dict | None = None, cfg: SandboxConfig | None = None) -> SandboxResult:
    cfg = cfg or SandboxConfig()
    program_path, weights_path = Path(program_path).resolve(), Path(weights_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="wsp_sbx_", dir=out_dir))
    in_hash = sha256_file(weights_path)
    prog_hash = sha256_file(program_path)
    # program gets its own copy so it cannot be swapped mid-run
    prog_copy = work / "program.py"
    shutil.copy2(program_path, prog_copy)
    helpers_dir = None
    if cfg.helper_modules:
        helpers_dir = work / "_helpers"
        helpers_dir.mkdir()
        for hm in cfg.helper_modules:
            shutil.copy2(Path(hm).resolve(), helpers_dir / Path(hm).name)
    kpath = None
    if knowledge is not None:
        kpath = work / "knowledge.json"
        kpath.write_text(json.dumps(knowledge))
    out_path = work / "edited.safetensors"          # child writes here; parent moves it after the child is dead
    result_path = work / "result.json"
    read_deny = [str(Path(p).expanduser().resolve()) for p in cfg.read_deny]  # expand in PARENT (child HOME differs)
    spec = {
        "program_path": str(prog_copy), "weights_path": str(weights_path), "knowledge_path": str(kpath) if kpath else None,
        "meta": meta or {}, "out_path": str(out_path), "result_path": str(result_path), "workdir": str(work),
        "allow_gradients": cfg.allow_gradients, "allow_new_tensors": cfg.allow_new_tensors,
        "blocked_imports": cfg.blocked_imports, "read_deny": read_deny,
        "helpers_dir": str(helpers_dir) if helpers_dir else None, "probe": cfg.probe,
    }
    spec_path = work / "spec.json"
    spec_path.write_text(json.dumps(spec))

    env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    env.update(HOME=str(work), TMPDIR=str(work), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", NO_PROXY="")
    if not cfg.gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (cfg.cpu_seconds, cfg.cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (cfg.max_output_bytes, cfg.max_output_bytes))
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (cfg.max_open_files, cfg.max_open_files))
        except ValueError:
            pass
        os.setsid()
        if sys.platform == "linux":  # die with the parent: a killed runner must never leave an orphan (A5 incident)
            import ctypes
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG

    cmd = (_unshare_prefix() if cfg.use_unshare else []) + [cfg.python, "-I", "-B", str(BOOTSTRAP), str(spec_path)]
    t0 = time.time()
    violations: list[str] = []
    stderr, stdout = "", ""
    proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            preexec_fn=limits)
    try:
        stdout, stderr = proc.communicate(timeout=cfg.timeout_s)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
    # F4: kill the whole process group, always (catches background grandchildren that stayed in the group).
    # Children that setsid() themselves escape this; only a container/cgroup (F1) closes that.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    if timed_out:
        stdout, stderr = proc.communicate()
    stderr = (stderr or "")[-2000:]
    stdout = (stdout or "")[-20000:]

    # The child's own report is advisory only (it ran attacker code). Parent decides.
    claimed, err = "error", None
    if timed_out:
        claimed, err = "timeout", f"exceeded {cfg.timeout_s}s"
    elif result_path.exists():
        try:
            res = json.loads(result_path.read_text())
            claimed, err, violations = res.get("status", "error"), res.get("error"), list(res.get("violations", []))
            if cfg.probe and res.get("traceback"):   # an agent iterating on probes needs the line that failed
                err = f"{err}\n{res['traceback'][-1500:]}"
        except Exception:
            claimed, err = "error", "unparseable result.json"
    else:
        claimed, err = "error", f"sandbox exited {proc.returncode} without result"

    status = claimed
    if sha256_file(weights_path) != in_hash:
        status, err = "tampered", "input checkpoint was modified"

    final_path, out_hash = None, None
    if status == "ok" and not cfg.probe:
        # F4: move the output into a parent-owned dir under a fresh name, THEN validate and hash it.
        accepted = out_dir / "accepted"
        accepted.mkdir(exist_ok=True)
        staged = accepted / f"{uuid.uuid4().hex}.safetensors"
        try:
            if out_path.is_symlink() or not out_path.is_file():
                raise ValueError("output missing or not a regular file")
            shutil.move(str(out_path), staged)
            problems = validate_output(weights_path, staged, allow_new=cfg.allow_new_tensors)   # F3
        except Exception as e:  # noqa: BLE001
            problems = [f"validation failed: {e!r}"]
        if problems:
            status, err = "invalid", "; ".join(problems[:10])
            staged.unlink(missing_ok=True)
        else:
            out_hash = sha256_file(staged)
            final_path = accepted / f"{out_hash[:16]}_{staged.stem[:8]}.safetensors"
            staged.rename(final_path)
    shutil.rmtree(work, ignore_errors=True)
    return SandboxResult(status=status, error=err, out_path=str(final_path) if final_path else None,
                         runtime_s=round(time.time() - t0, 3), input_sha256=in_hash, output_sha256=out_hash,
                         program_sha256=prog_hash, violations=violations, stderr_tail=stderr, stdout_tail=stdout)


def validate_output(input_path: Path, output_path: Path, allow_new: bool = False) -> list[str]:
    """F3: parent-side validation (never trust the sandboxed process). Streams tensor by tensor."""
    import torch
    from safetensors import safe_open
    problems = []
    with safe_open(str(input_path), framework="pt") as fi, safe_open(str(output_path), framework="pt") as fo:
        ik, ok = set(fi.keys()), set(fo.keys())
        missing, new = sorted(ik - ok), sorted(ok - ik)
        if missing:
            problems.append(f"missing tensors: {missing[:5]}")
        if new and not allow_new:
            problems.append(f"new tensors not allowed (parameter-count loophole): {new[:5]}")
        for k in sorted(ik & ok):
            a, b = fi.get_slice(k), fo.get_slice(k)
            if a.get_shape() != b.get_shape():
                problems.append(f"{k}: shape {b.get_shape()} != {a.get_shape()}")
                continue
            if a.get_dtype() != b.get_dtype():
                problems.append(f"{k}: dtype {b.get_dtype()} != {a.get_dtype()}")
                continue
            t = fo.get_tensor(k)
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                problems.append(f"{k}: contains NaN/inf")
    return problems


def load_verified(path: str | Path, expected_sha256: str) -> dict:
    """Evaluator-side load: re-hash before use so a swapped file is never scored (F4)."""
    from safetensors.torch import load_file
    if sha256_file(Path(path)) != expected_sha256:
        raise RuntimeError(f"checkpoint {path} hash mismatch: refusing to evaluate")
    return load_file(str(path))
