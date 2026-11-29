"""Content-checked checkpoints for a raw recording and its individual objects."""

import hashlib
import inspect
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from sam3d_common import digest
from tracking_spec import write_json


def read(path):
    return json.loads(path.read_text())


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def files(root, patterns):
    result = {}
    for pattern in patterns:
        for path in root.glob(pattern):
            for item in path.rglob("*") if path.is_dir() else [path]:
                if item.is_file():
                    result[str(item.relative_to(root))] = digest(item)
    return result


def choose_output(source, preferred, automatic, source_hash):
    if not automatic:
        return preferred
    outputs = preferred.parent.parent
    candidates = []
    for path in outputs.glob("*/*/pipeline_manifest.json"):
        try:
            m = read(path)
        except (ValueError, OSError):
            continue
        if m.get("source_sha256"):
            matches = m["source_sha256"] == source_hash
        else:
            matches = m.get("source") == str(source) and m.get("status") == "complete"
            if matches and (path.parent / "inspect/audit.json").is_file():
                matches = (
                    read(path.parent / "inspect/audit.json").get("sha256")
                    == source_hash
                )
        if matches:
            candidates.append(
                (bool(m.get("source_sha256")), path.stat().st_mtime_ns, path.parent)
            )
    if candidates:
        return max(candidates)[2]
    if preferred.exists() and any(p.name != ".run.lock" for p in preferred.iterdir()):
        return preferred.with_name(f"{preferred.name}-{source_hash[:12]}")
    return preferred


class Stages:
    def __init__(self, root, source, source_hash, plan):
        self.root = root
        self.path = root / "pipeline_manifest.json"
        self.data = read(self.path) if self.path.exists() else {}
        if self.data.get("source_sha256", source_hash) != source_hash or (
            self.data
            and not self.data.get("source_sha256")
            and self.data.get("source") != str(source)
        ):
            raise ValueError("Recording does not match the selected output")
        if (
            not self.data
            and root.exists()
            and any(p.name != ".run.lock" for p in root.iterdir())
        ):
            raise ValueError("Cannot adopt directory without a pipeline manifest")
        self.legacy = (
            not self.data.get("source_sha256") and self.data.get("status") == "complete"
        )
        self.legacy = self.legacy or "legacy_rebuilt" in self.data
        if self.legacy:
            self.data.setdefault("legacy_rebuilt", [])
        self.data.update(source=str(source), source_sha256=source_hash)
        self.entries = self.data.setdefault("stages", {})
        self.plan = plan
        self.decisions = []
        self.pending = set()
        self.rebuilt = set(self.data.get("legacy_rebuilt", []))

    def save(self):
        if not self.plan:
            write_json(self.path, self.data)

    def object_stage(self, name):
        """Scope artifact patterns and checkpoint names to one object."""
        def stage(label, key, deps, patterns, action, **kwargs):
            self.stage(f"{name}/{label}", key, deps, [f"{name}/{p}" for p in patterns],
                       action, **kwargs)

        return stage

    def stage(self, name, key, deps, patterns, action, *, adopt=None, clean=None):
        # A changed dependency may reproduce identical bytes. In execution use the
        # newly verified content hash; in a dry run conservatively mark its consumers.
        inputs = signature(
            [
                key,
                inspect.getsource(action),
                [self.entries.get(d, {}).get("result") for d in deps],
            ]
        )
        old = self.entries.get(name)
        pending = self.pending.intersection(deps)
        hashes = files(self.root, patterns)
        reason = "no verified checkpoint"
        if old and old.get("inputs") == inputs and not pending:
            if hashes and hashes == old.get("files"):
                self.decisions.append(
                    {
                        "stage": name,
                        "action": "reuse",
                        "reason": "inputs and outputs verified",
                    }
                )
                return
            reason = "output missing or modified"
        elif old or pending:
            reason = "inputs or implementation changed"
        if (
            self.legacy
            and not old
            and not pending
            and not self.rebuilt.intersection(deps)
            and hashes
            and adopt is not None
        ):
            try:
                verified = adopt()
            except (BadZipFile, ValueError, OSError, KeyError, TypeError, IndexError):
                verified = False
            if verified:
                self.entries[name] = {
                    "inputs": inputs,
                    "files": hashes,
                    "result": signature([inputs, hashes]),
                }
                self.decisions.append(
                    {
                        "stage": name,
                        "action": "adopt",
                        "reason": "verified historical artifacts",
                    }
                )
                self.save()
                return
        self.decisions.append({"stage": name, "action": "run", "reason": reason})
        if self.plan:
            self.pending.add(name)
            return
        # A failed or interrupted worker must never leave a reusable checkpoint.
        self.rebuilt.add(name)
        if self.legacy:
            self.data["legacy_rebuilt"] = sorted(self.rebuilt)
        self.entries[name] = {"status": "running"}
        self.data["status"] = "running"
        self.save()
        with TemporaryDirectory(prefix=".prior-", dir=self.root) as tmp:
            backup = Path(tmp)
            paths = {
                p
                for pattern in (patterns if clean is None else clean)
                for p in self.root.glob(pattern)
            }
            paths = [p for p in sorted(paths) if not any(a in paths for a in p.parents)]
            for p in paths:
                dest = backup / p.relative_to(self.root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                p.rename(dest)
            try:
                action()
                hashes = files(self.root, patterns)
                if not hashes:
                    raise ValueError(f"{name} produced no outputs")
            except BaseException:
                for p in paths:
                    if p.is_dir():
                        shutil.rmtree(p)
                    elif p.exists():
                        p.unlink()
                    p.parent.mkdir(parents=True, exist_ok=True)
                    (backup / p.relative_to(self.root)).rename(p)
                raise
        self.entries[name] = {
            "inputs": inputs,
            "files": hashes,
            "result": signature([inputs, hashes]),
        }
        self.save()
