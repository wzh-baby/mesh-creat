#!/usr/bin/env python3
"""Apply the externally isolated worker's sandbox setting to pinned USDCraft."""
import os
import sys
from pathlib import Path


def require_codex_backend(backend):
    if backend != "codex":
        raise ValueError(f"Unsupported backend {backend!r}. Set backend to 'codex' or omit it.")


def sandbox_mode(requested):
    return "danger-full-access" if os.environ.get("USDCRAFT_ALLOW_UNSANDBOXED") == "1" else requested


def worker_environment():
    env = os.environ.copy()
    if sandbox_mode("workspace-write") == "danger-full-access":
        launcher = str(Path(__file__).resolve())
        original = env.get("USDCRAFT_CODEX_BIN") or "codex"
        if original != launcher:
            env["MESH_WORKER_CODEX_EXECUTABLE"] = original
        env["USDCRAFT_CODEX_BIN"] = launcher
    return env


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["exec"]:
        # The pinned runtime passes exactly one explicit sandbox mode per exec.
        if args.count("--sandbox") != 1:
            sys.exit("Unexpected USDCraft invocation: expected one --sandbox argument")
        index = args.index("--sandbox") + 1
        if args[index:index + 1] not in (["workspace-write"], ["read-only"]):
            sys.exit("Unexpected USDCraft sandbox mode")
        args[index] = sandbox_mode(args[index])
    executable = os.environ.get("MESH_WORKER_CODEX_EXECUTABLE") or "codex"
    os.execvp(executable, [executable, *args])
