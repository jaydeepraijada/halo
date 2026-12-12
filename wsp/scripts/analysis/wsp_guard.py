"""Minimal public stand-in for the private run guard: runs one command with a timeout and a log file.

The private guard also enforced host-memory floors and a systemd memory cap on a shared machine; those options are
accepted and ignored here. Only the `drive` loops of build_corpus.py and teacher_baseline.py use it.
"""
import subprocess
from pathlib import Path
from types import SimpleNamespace


def run_guarded(cmd, cwd=None, env=None, log_path=None, timeout_s=None, **_ignored):
    log = Path(log_path) if log_path else None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    with (open(log, "w") if log else open("/dev/null", "w")) as fh:
        try:
            rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            return SimpleNamespace(status="timeout", returncode=None)
    return SimpleNamespace(status="done" if rc == 0 else "failed", returncode=rc)
