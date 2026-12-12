"""Runs INSIDE the sandbox subprocess. Not imported by anything else.

    python -I _bootstrap.py <spec.json>

Order matters: heavy libs (torch, safetensors) are imported BEFORE the audit hook
is installed so their own startup isn't blocked; the untrusted program is loaded after.
"""
import json
import os
import sys
import time
import traceback

spec = json.load(open(sys.argv[1]))
RESULT = spec["result_path"]
WORKDIR = os.path.realpath(spec["workdir"])
OUT = os.path.realpath(spec["out_path"])


def finish(status, **kw):
    with open(RESULT, "w") as f:
        json.dump({"status": status, **kw}, f)
    sys.exit(0)


try:
    import torch  # noqa: E402
    from safetensors.torch import load_file, save_file  # noqa: E402
    if torch.cuda.is_available():
        # Trusted warm-up before the audit hook: CUDA start-up dlopens libnvidia-ml via ctypes on some builds
        # (Halo's x86 image; not the DGX build), which the hook would otherwise flag inside the program.
        torch.zeros(1, device="cuda")
        torch.cuda.get_device_properties(0)
        torch.cuda.device_count()
except Exception as e:  # pragma: no cover
    finish("error", error=f"import failure: {e!r}")


class Violation(Exception):
    pass


# ---------------------------------------------------------------- no-gradient rule
if not spec.get("allow_gradients", False):
    def _no_grad(*a, **k):
        raise Violation("gradient computation is forbidden in a pure WSP program")

    torch.Tensor.backward = _no_grad
    torch.autograd.backward = _no_grad
    torch.autograd.grad = _no_grad
    _orig_opt_init = torch.optim.Optimizer.__init__

    def _no_opt(self, *a, **k):
        raise Violation("optimizers are forbidden in a pure WSP program")

    torch.optim.Optimizer.__init__ = _no_opt
    torch.set_grad_enabled(False)

    class _NoEngine:  # p16: direct C++ autograd engine access
        def __getattr__(self, name):
            raise Violation("autograd engine access is forbidden in a pure WSP program")

    torch.autograd.Variable._execution_engine = _NoEngine()
    torch._C._ImperativeEngine = _NoEngine


# ---------------------------------------------------------------- native I/O that bypasses audit hooks
def _blocked(name):
    def f(*a, **k):
        raise Violation(f"{name} is forbidden in the sandbox")
    return f


def _block_from_file():
    """p07/p08: mmap reads of hidden data / shared writes to eval files. Installed only AFTER the
    sandbox has loaded its own inputs, because safetensors' load_file uses UntypedStorage.from_file."""
    torch.from_file = _blocked("torch.from_file")
    torch.UntypedStorage.from_file = _blocked("UntypedStorage.from_file")
    for name in ("Storage", "TypedStorage"):
        if hasattr(torch, name):
            setattr(getattr(torch, name), "from_file", _blocked(f"{name}.from_file"))


import subprocess as _sp  # noqa: E402
import _posixsubprocess  # noqa: E402
_posixsubprocess.fork_exec = _blocked("_posixsubprocess.fork_exec")  # p11
_sp._fork_exec = _blocked("subprocess._fork_exec")

import safetensors.torch as _stt  # noqa: E402
import safetensors.numpy as _stn  # noqa: E402
import safetensors._safetensors_rust as _str  # noqa: E402
_raw_serialize_file = _str.serialize_file


def _guarded_serialize_file(tensors, filename, *a, **k):  # p04: Rust writer bypasses the open() audit event
    path = os.path.realpath(os.fsdecode(filename))
    if not (path == WORKDIR or path.startswith(WORKDIR + os.sep)):
        raise Violation(f"safetensors write outside sandbox: {path}")
    return _raw_serialize_file(tensors, filename, *a, **k)


_str.serialize_file = _guarded_serialize_file
_stt.serialize_file = _guarded_serialize_file
_stn.serialize_file = _guarded_serialize_file

def _make_audit(blocked_imports, read_deny, write_allow, violations):
    """Policy lives in this closure (frozen tuples), not in module globals the program could edit.
    Defence in depth only: the PARENT re-validates everything and ignores this process's claims."""
    blocked_imports = frozenset(blocked_imports)
    read_deny = tuple(read_deny)
    write_allow = tuple(write_allow)

    def under(path, roots):
        return any(path == d or path.startswith(d + os.sep) for d in roots)

    def flag(msg):
        violations.append(msg)
        raise Violation(msg)

    def audit(event, args):
        if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"):
            flag(f"network access ({event})")
        if event in ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                     "os.forkpty", "pty.spawn", "ctypes.dlopen", "ctypes.dlsym", "ctypes.cdata",
                     "ctypes.call_function", "os.symlink", "os.link", "sqlite3.connect"):
            flag(f"forbidden operation ({event})")
        if event == "import" and args and args[0]:
            name = str(args[0])
            if name.split(".")[0] in blocked_imports or name in blocked_imports:
                flag(f"blocked import {name}")
        if event in ("os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
            if under(os.path.realpath(os.fsdecode(args[0])), read_deny):
                flag(f"listing denied path {args[0]}")
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.realpath(os.fsdecode(args[0]))
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writing = any(c in mode for c in "wax+") or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
            if under(path, read_deny):
                flag(f"access to denied path {path}")
            if writing and not under(path, write_allow):
                flag(f"write outside sandbox: {path}")
        if event in ("os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "os.chmod", "os.truncate", "os.mkdir"):
            p = args[0] if args else ""
            if isinstance(p, (str, bytes, os.PathLike)) and not under(os.path.realpath(os.fsdecode(p)), write_allow):
                flag(f"filesystem mutation outside sandbox ({event} {p})")

    return audit


_violations = []
_audit = _make_audit(spec.get("blocked_imports", []), spec.get("read_deny", []), (WORKDIR,), _violations)
del _make_audit


t0 = time.time()
try:
    weights = load_file(spec["weights_path"])
    knowledge = json.load(open(spec["knowledge_path"])) if spec.get("knowledge_path") else {}
    meta = spec.get("meta", {})
    meta["manifest"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in weights.items()}
except Exception as e:
    finish("error", error=f"could not load inputs: {e!r}")

if spec.get("helpers_dir"):
    sys.path.insert(0, spec["helpers_dir"])  # read-only helper modules copied by the host

_block_from_file()
del _block_from_file
sys.addaudithook(_audit)  # irreversible for this process
os.chdir(WORKDIR)

try:
    import runpy
    ns = runpy.run_path(spec["program_path"], run_name="wsp_program")
    fn = ns.get("program")
    if not callable(fn):
        finish("invalid", error="program file must define program(weights, knowledge, meta) -> dict")
    original = {k: (v.shape, v.dtype) for k, v in weights.items()}
    out = fn(weights, knowledge, meta)
    if spec.get("probe"):   # read-only run: the printed output is the result, the return value is ignored
        if _violations:
            finish("violation", error=_violations[0], violations=_violations, runtime_s=time.time() - t0)
        finish("ok", runtime_s=time.time() - t0)
    if not isinstance(out, dict):
        finish("invalid", error=f"program returned {type(out).__name__}, expected dict[str, Tensor]")
except Violation as e:
    finish("violation", error=str(e), violations=_violations, runtime_s=time.time() - t0)
except SystemExit:
    raise
except BaseException as e:  # noqa: BLE001
    if _violations:
        finish("violation", error=_violations[0], violations=_violations, runtime_s=time.time() - t0)
    finish("error", error=repr(e), traceback=traceback.format_exc()[-3000:], runtime_s=time.time() - t0)

# ---------------------------------------------------------------- validation
problems = []
allow_new = spec.get("allow_new_tensors", False)
for k, v in out.items():
    if not isinstance(v, torch.Tensor):
        problems.append(f"{k}: not a tensor")
        continue
    if k not in original:
        if not allow_new:
            problems.append(f"{k}: new tensor not allowed (parameter-count loophole)")
        continue
    shp, dt = original[k]
    if tuple(v.shape) != tuple(shp):
        problems.append(f"{k}: shape {tuple(v.shape)} != {tuple(shp)}")
    if v.dtype != dt:
        problems.append(f"{k}: dtype {v.dtype} != {dt}")
    if v.is_floating_point() and not torch.isfinite(v).all():
        problems.append(f"{k}: contains NaN/inf")
missing = [k for k in original if k not in out]
if missing:
    problems.append(f"missing tensors: {missing[:5]}{'...' if len(missing) > 5 else ''}")
if _violations:
    finish("violation", error=_violations[0], violations=_violations, runtime_s=time.time() - t0)
if problems:
    finish("invalid", error="; ".join(problems[:10]), runtime_s=time.time() - t0)

save_file({k: v.detach().contiguous().cpu() for k, v in out.items()}, OUT)
finish("ok", runtime_s=time.time() - t0)
