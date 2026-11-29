#!/usr/bin/env python3
"""Install or verify the pinned USDCraft runtime."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from codex_worker import sandbox_mode

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "configs/usdcraft.version.json"


def version():
    data = json.loads(VERSION.read_text())
    repository, commit = data.get("repository"), data.get("commit")
    if not isinstance(repository, str) or not isinstance(commit, str) or len(commit) != 40:
        raise ValueError("Invalid configs/usdcraft.version.json")
    return repository, commit


def command(args, cwd=None):
    return subprocess.run(args, cwd=cwd, check=True)


def check(repo):
    _, expected = version()
    repo = Path(repo).resolve()
    if not (repo / ".git").is_dir():
        raise ValueError(f"USDCraft checkout is missing: {repo}")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if actual != expected:
        raise ValueError(f"USDCraft version mismatch: {actual}, expected {expected}")
    python = repo / ".venv/bin/python"
    if not python.is_file():
        raise ValueError(f"USDCraft virtual environment is missing: {python}")
    print(json.dumps({"repo": str(repo), "commit": actual, "python": str(python)}, indent=2))


def check_codex_worker(repo):
    check(repo)
    codex = os.environ.get("USDCRAFT_CODEX_BIN") or "codex"
    login = subprocess.run([codex, "login", "status"], capture_output=True, text=True, timeout=30)
    if login.returncode or "logged in using chatgpt" not in (login.stdout + login.stderr).lower():
        raise ValueError("Run codex login with ChatGPT as the worker's service user")
    parent = Path(repo).resolve() / "data/local/reconstruction_author_runs"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="worker-check-", dir=parent) as temp:
        profile = ":danger-full-access" if sandbox_mode("workspace-write") == "danger-full-access" else ":workspace"
        command([codex, "sandbox", "-P", profile, "--", "touch", "write-test"], cwd=temp)
        if not (Path(temp) / "write-test").is_file():
            raise ValueError("Codex workspace write was not visible to the USDCraft host")
    print(f"ChatGPT login and Codex write verified using {profile}; no model request was sent.")


def install(repo):
    repository, expected = version()
    repo = Path(repo).resolve()
    repo.parent.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        command(["git", "clone", "--filter=blob:none", repository, str(repo)], cwd=repo.parent)
    elif not (repo / ".git").is_dir():
        raise ValueError(f"Refusing to replace non-git path: {repo}")
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, text=True).strip()
    if dirty:
        raise ValueError("USDCraft checkout has tracked changes")
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if current != expected:
        command(["git", "fetch", "--depth", "1", "origin", expected], cwd=repo)
        command(["git", "checkout", "--detach", expected], cwd=repo)
    python = repo / ".venv/bin/python"
    if not python.is_file():
        command([sys.executable, "-m", "venv", str(repo / ".venv")], cwd=repo)
    requirements = repo / "requirements.txt"
    if requirements.is_file():
        command([str(python), "-m", "pip", "install", "-r", str(requirements)], cwd=repo)
    command([str(python), "-m", "pip", "install", "-e", "."], cwd=repo)
    check(repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--install", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--check-codex-worker", action="store_true", help="Check service-user login and external worker workspace at deployment")
    parser.add_argument("--repo", type=Path, default=ROOT / "third_party/USDCraft")
    args = parser.parse_args()
    if args.install:
        install(args.repo)
    elif args.check_codex_worker:
        check_codex_worker(args.repo)
    else:
        check(args.repo)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"USDCraft setup error: {exc}", file=sys.stderr)
        raise SystemExit(1)
