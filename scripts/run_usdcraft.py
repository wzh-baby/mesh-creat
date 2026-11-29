#!/usr/bin/env python3
"""Reconstruct a hinged asset through the pinned official USDCraft CLI.

The coordinator uses only the standard library. Geometry/agent dependencies live
in third_party/USDCraft/.venv, independently of the SAM3D runtime.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from codex_worker import require_codex_backend, worker_environment
from export_object_textures import has_texture_candidates
from observe_functional_geometry import guidance as functional_guidance
from observe_functional_geometry import load_requirements
from rigid_physics_plan import PHYSICS_PLAN_MODES, RIGID_PLAN_MODE
from validate_hinges import validate_urdf
from validate_physics import (
    author_physics_guidance,
    physics_options,
    record_estimates,
    validate_physics,
)
from validate_structure import (
    author_guidance,
    copy_evidence,
    load_structure,
    validate_structure,
)

ROOT = Path(__file__).resolve().parents[1]
MESH_SUFFIXES = {
    ".glb",
    ".gltf",
    ".obj",
    ".stl",
    ".ply",
    ".off",
    ".xyz",
    ".usd",
    ".usda",
    ".usdc",
    ".usdz",
}
AXES = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")


def resolve(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Paths must be non-empty strings")
    return (base / Path(value).expanduser()).resolve()


def build_plan(config_path, *, workspace=ROOT):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    check_keys(
        config,
        {
            "source_mesh",
            "image",
            "output",
            "structure_plan",
            "interaction_manifest",
            "physics_only",
            "backend",
            "frame",
            "options",
            "validation",
            "structure",
            "functional_requirements",
            "physics",
        },
        "config",
    )
    require_codex_backend(config.get("backend", "codex"))
    for key in ("source_mesh", "image", "output"):
        if key not in config:
            raise ValueError(f"Missing config field: {key}")
    paths = {
        key: resolve(config_path.parent, config[key])
        for key in ("source_mesh", "image", "output")
    }
    physics_only = config.get("physics_only", False)
    if type(physics_only) is not bool:
        raise ValueError("physics_only must be a boolean")
    structure_plan_path = (
        resolve(config_path.parent, config["structure_plan"])
        if "structure_plan" in config
        else None
    )
    structure_plan = None
    if structure_plan_path is not None:
        if not structure_plan_path.is_file():
            raise ValueError(f"Missing structure_plan: {structure_plan_path}")
        structure_plan = json.loads(structure_plan_path.read_text())
        if structure_plan.get("mode") not in PHYSICS_PLAN_MODES or not structure_plan.get("physics_pending"):
            raise ValueError("Expected a pending structure or rigid mesh physics plan")
    rigid = bool(structure_plan and structure_plan["mode"] == RIGID_PLAN_MODE)
    if rigid:
        source_mesh = paths["source_mesh"]
        if (source_mesh != resolve(structure_plan_path.parent, structure_plan["assembled_visual"])
                or not source_mesh.is_file()
                or sha256(source_mesh) != structure_plan.get("source_mesh_sha256")):
            raise ValueError("Rigid source mesh changed after physics preparation")
    if physics_only and structure_plan is None:
        raise ValueError("physics_only requires structure_plan")
    interaction_manifest_path = None
    interaction_manifest = None
    if physics_only:
        if "interaction_manifest" not in config:
            raise ValueError(
                "physics_only requires interaction_manifest; run the MuJoCo interaction gate first"
            )
        interaction_manifest_path = resolve(config_path.parent, config["interaction_manifest"])
        if not interaction_manifest_path.is_file():
            raise ValueError(f"Missing interaction_manifest: {interaction_manifest_path}")
        interaction_manifest = json.loads(interaction_manifest_path.read_text())
        if interaction_manifest.get("status") != "interaction_ready" or not interaction_manifest.get("ready_for_usdcraft"):
            raise ValueError(
                "Interaction validation failed; read interaction_validation.json before running USDCraft"
            )
    workspace = Path(workspace).resolve()
    repo = Path(
        os.environ.get("USDCRAFT_REPO", str(workspace / "third_party/USDCraft"))
    ).expanduser().resolve()
    output = paths["output"]
    outputs_root = Path(
        os.environ.get("USDCRAFT_OUTPUT_ROOT", str(workspace / "outputs"))
    ).expanduser().resolve()
    if not output.is_relative_to(outputs_root) or output == outputs_root:
        raise ValueError(
            "output must be a new subdirectory of this worktree's outputs/"
        )
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh directory: {output}")
    if paths["source_mesh"].suffix.lower() not in MESH_SUFFIXES:
        raise ValueError("Unsupported source_mesh extension")
    if paths["image"].suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("image must be PNG, JPEG or WebP")
    frame = config.get("frame", {})
    check_keys(frame, {"up_axis", "front_axis", "meters_per_unit"}, "frame")
    for key in ("up_axis", "front_axis"):
        if key in frame and frame[key] not in AXES:
            raise ValueError(f"frame.{key} must be one of {sorted(AXES)}")
    if (
        "up_axis" in frame
        and "front_axis" in frame
        and frame["up_axis"][-1] == frame["front_axis"][-1]
    ):
        raise ValueError("up_axis and front_axis must be perpendicular")
    if "meters_per_unit" in frame:
        scale = frame["meters_per_unit"]
        if type(scale) not in {int, float} or not math.isfinite(scale) or scale <= 0:
            raise ValueError("meters_per_unit must be finite and positive")
    options = config.get("options", {})
    check_keys(
        options,
        {
            "prompt",
            "guidance",
            "label",
            "model",
            "reasoning",
            "mesh_cleanup",
            "image_observation",
            "keep_workspace",
        },
        "options",
    )
    for key in ("mesh_cleanup", "image_observation", "keep_workspace"):
        if key in options and type(options[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("prompt", "guidance", "label", "model", "reasoning"):
        if key in options and (
            not isinstance(options[key], str) or not options[key].strip()
        ):
            raise ValueError(f"{key} must be a non-empty string")
    if ("model" in options) != ("reasoning" in options):
        raise ValueError("Codex model and reasoning overrides must be paired")
    check_keys(
        config.get("validation", {}),
        {"min_hinges", "required_joints", "allow_unobserved_structure"},
        "validation",
    )
    allow_unobserved = config.get("validation", {}).get(
        "allow_unobserved_structure", False
    )
    if type(allow_unobserved) is not bool:
        raise ValueError("allow_unobserved_structure must be boolean")
    if "structure" not in config and structure_plan is None and not allow_unobserved:
        raise ValueError(
            "Multi-view structure evidence is required; run observe-structure first. "
            "Single-view legacy use requires validation.allow_unobserved_structure=true "
            "and cannot pass structure validation."
        )
    validation = {
        "min_hinges": 1,
        "required_joints": [],
        **config.get("validation", {}),
    }
    validation.pop("allow_unobserved_structure", None)
    if type(validation["min_hinges"]) is not int or validation["min_hinges"] < 0:
        raise ValueError("min_hinges must be a non-negative integer")
    if not isinstance(validation["required_joints"], list) or any(
        not isinstance(v, str) or not v for v in validation["required_joints"]
    ):
        raise ValueError("required_joints must be a list of non-empty strings")
    structure_path, structure_hash, observation = None, None, None
    source_image = str(paths["image"])
    structure_profile = "cabinet"
    if "structure" in config:
        structure_path = resolve(config_path.parent, config["structure"])
        if structure_path.is_file():
            observation = load_structure(structure_path)
            structure_profile = observation.get("profile", "cabinet")
            structure_hash = sha256(structure_path)
            paths["image"] = structure_path.parent / observation["image"]
            options = dict(options)
            options["guidance"] = (
                options.get("guidance", "") + " " + author_guidance(observation)
            )
    if structure_plan is not None:
        options = dict(options)
        parts = [part.get("name", "") for part in structure_plan.get("parts", [])]
        joints = [
            f"{joint.get('name', '')}:{joint.get('type', joint.get('relation', 'fixed'))}"
            for joint in structure_plan.get("joints", [])
        ]
        options["guidance"] = (
            options.get("guidance", "")
            + ("\n\nRIGID MESH HANDOFF. " if rigid else "\n\nSTRUCTURE-ONLY HANDOFF. ")
            + "Preserve the supplied visual mesh, part inventory, "
            "part transforms and joint relations. Do not reconstruct, repartition, "
            "smooth, or replace visual geometry. The downstream task is physical "
            "property estimation and asset compilation only. Parts="
            + json.dumps(parts, ensure_ascii=False)
            + " joints="
            + json.dumps(joints, ensure_ascii=False)
            + ". Export these revolute joints as unlimited (URDF continuous, USD without angular stops): "
            + json.dumps([j["name"] for j in structure_plan.get("joints",[]) if j.get("continuous")])
        ).strip()
        if physics_only:
            # Prevent a second visual/geometry pass inside the physics stage.
            options["mesh_cleanup"] = False
            options["image_observation"] = False
    functional_path, functional_hash = None, None
    if "functional_requirements" in config:
        if structure_path is None or not structure_path.is_file():
            raise ValueError("Functional requirements need structure evidence")
        functional_path = resolve(config_path.parent, config["functional_requirements"])
        requirements = load_requirements(functional_path, structure_path)
        functional_hash = sha256(functional_path)
        options["guidance"] = options.get("guidance", "") + functional_guidance(
            requirements
        )
    elif structure_path is not None:
        options["guidance"] = options.get("guidance", "") + functional_guidance(
            {"assessments": []}
        )
    physics = physics_options(config.get("physics", {}))
    options["guidance"] = (
        options.get("guidance", "") + "\n\n" + author_physics_guidance(physics)
    ).strip()
    command = [
        str(repo / ".venv/bin/python"),
        "-m",
        "usdcraft.cli",
        "reconstruction-codex",
        str(paths["source_mesh"]),
        "--image",
        str(paths["image"]),
        "--repo-root",
        str(repo),
        "--json",
    ]
    for key, value in {**frame, **options}.items():
        flag = "--" + key.replace("_", "-")
        if key == "image_observation":
            command.append(flag if value else "--no-image-observation")
        elif type(value) is bool:
            if value:
                command.append(flag)
        else:
            # The equals form also accepts negative axis tokens without shell quoting.
            text = " ".join(str(value).split())
            command.append(f"{flag}={text}")
    missing = [
        str(paths[key])
        for key in ("source_mesh", "image")
        if not paths[key].is_file() or paths[key].stat().st_size == 0
    ]
    if structure_plan_path is not None and not structure_plan_path.is_file():
        missing.append(str(structure_plan_path))
    if interaction_manifest_path is not None and not interaction_manifest_path.is_file():
        missing.append(str(interaction_manifest_path))
    if structure_path is not None and not structure_path.is_file():
        missing.append(str(structure_path))
    return {
        "config": str(config_path),
        **{key: str(value) for key, value in paths.items()},
        "repo": str(repo),
        "backend": "codex",
        "command": command,
        "validation": validation,
        "physics": physics,
        "missing_inputs": missing,
        "input_ready": not missing,
        "runtime_installed": Path(command[0]).is_file(),
        "frame": frame,
        "source_image": source_image,
        "structure": str(structure_path) if structure_path else None,
        "structure_sha256": structure_hash,
        "structure_plan": str(structure_plan_path) if structure_plan_path else None,
        "structure_plan_sha256": sha256(structure_plan_path) if structure_plan_path else None,
        "interaction_manifest": str(interaction_manifest_path) if interaction_manifest_path else None,
        "interaction_manifest_sha256": sha256(interaction_manifest_path) if interaction_manifest_path else None,
        "physics_only": physics_only,
        "rigid": rigid,
        "functional_requirements": str(functional_path) if functional_path else None,
        "functional_requirements_sha256": functional_hash,
        "structure_profile": structure_profile,
        "observation_model": options.get("model") or (
            observation.get("model") if observation and observation.get("model") != "CLI default" else None
        ),
        "observation_reasoning": options.get("reasoning") or (
            observation.get("reasoning") if observation and observation.get("reasoning") != "CLI default" else None
        ),
    }


def verify_checkout(plan):
    repo = Path(plan["repo"])
    expected = json.loads((ROOT / "configs/usdcraft.version.json").read_text())[
        "commit"
    ]
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    if actual != expected:
        raise ValueError(f"USDCraft version mismatch: {actual}, expected {expected}")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, text=True
    ).strip()
    if dirty:
        raise ValueError(
            "USDCraft tracked source has local changes; restore the pinned runtime first"
        )
    if not Path(plan["command"][0]).is_file():
        raise ValueError(
            "USDCraft runtime missing; run python3 scripts/setup_usdcraft.py --install"
        )
    return actual


def run_logged(command, repo, output, name, *, env=None):
    """Keep JSON stdout separate from streamed stderr; stop descendants on Ctrl-C."""
    with (
        (output / f"{name}.stdout.json").open("w") as stdout,
        (output / f"{name}.stderr.log").open("w") as stderr,
    ):
        process = subprocess.Popen(
            command,
            cwd=repo,
            stdout=stdout,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env=env,
        )
        try:
            for line in process.stderr:
                stderr.write(line)
                stderr.flush()
                print(line, end="", file=sys.stderr, flush=True)
            return process.wait()
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
        finally:
            process.stderr.close()


def collect(plan, record_id, output, *, generated=False):
    if not isinstance(record_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", record_id):
        raise ValueError("Invalid record_id")
    repo = Path(plan["repo"])
    validator = [
        plan["command"][0],
        "-m",
        "usdcraft.cli",
        "reconstruction-validate",
        record_id,
        "--repo-root",
        str(repo),
    ]
    if run_logged(validator, repo, output, "official_validation"):
        raise ValueError(
            "Official reconstruction-validate failed; see official_validation.stderr.log/stdout.json"
        )
    record = repo / "data/records" / record_id
    artifacts = repo / "data/cache/record_materialization" / record_id
    for name in (
        "model.urdf",
        "model.usdz",
        "isaac/model.usdc",
        "isaac/model_newton.usdc",
        "compile_report.json",
    ):
        if not (artifacts / name).is_file():
            raise ValueError(f"Missing official artifact: {name}")
    # Copy the entire dependency trees, not just USD/URDF entry points.
    shutil.copytree(record, output / "record")
    with TemporaryDirectory(dir=output) as folder:
        staged = Path(folder) / "artifacts"
        shutil.copytree(artifacts, staged)
        if plan.get("physics_only") and plan.get("interaction_manifest"):
            handoff = Path(plan["interaction_manifest"])
            if sha256(handoff) != plan["interaction_manifest_sha256"]:
                raise ValueError("Interaction handoff changed since planning")
            manifest = json.loads(handoff.read_text())
            inventory = handoff.parent / manifest.get("collision", "collision") / "collision_plan.json"
            if manifest.get("collision_plan_sha256") and (not inventory.is_file() or sha256(inventory) != manifest["collision_plan_sha256"]):
                raise ValueError("Compiled collision inventory changed after validation")
            if inventory.is_file():
                compiled = json.loads(inventory.read_text())
                if compiled.get("mode") == "adaptive":
                    if compiled["source_structure_plan_sha256"] != plan["structure_plan_sha256"]:
                        raise ValueError("Collision inventory belongs to another structure plan")
                    runtime = os.environ.get("MESH_PYTHON", str(ROOT / ".venv-sam3d/bin/python"))
                    from sam3d_common import mesh_library_environment
                    subprocess.run([runtime, str(ROOT / "scripts/bind_collision_assets.py"),
                                    str(staged), str(inventory)], check=True, env=mesh_library_environment(os.environ))
        staged.rename(output / "artifacts")
    urdf = output / "artifacts/model.urdf"
    report = validate_urdf(urdf, **plan["validation"])
    if plan.get("structure_plan"):
        import xml.etree.ElementTree as ET
        exported={j.get("name"):j for j in ET.parse(urdf).getroot().findall("joint")}
        for j in json.loads(Path(plan["structure_plan"]).read_text()).get("joints",[]):
            if j.get("continuous") and (j["name"] not in exported or exported[j["name"]].get("type")!="continuous"):
                report["ok"]=False
                report["errors"].append(f"Missing continuous rotation for {j['name']}")
    if plan.get("rigid"):
        import xml.etree.ElementTree as ET

        root = ET.parse(urdf).getroot()
        if len(root.findall("link")) != 1 or root.findall("joint"):
            report["ok"] = False
            report["errors"].append("Rigid mesh export requires exactly one link and zero joints")
    textures = output / "artifacts/textures"
    if has_texture_candidates(urdf):
        code = run_logged(
            [
                plan["command"][0],
                str(ROOT / "scripts/export_object_textures.py"),
                str(urdf),
                "--output",
                str(textures),
            ],
            repo,
            output,
            "texture_export",
        )
        if code:
            raise ValueError("Object texture export failed; see texture_export.stderr.log")
    else:
        textures.mkdir()
        dump(textures / "manifest.json", {"status": "no_basecolor_texture", "maps": []})
    dump(output / "hinges.json", report)
    estimates, policy_requested = record_estimates(output / "record")
    physical = validate_physics(
        output / "artifacts",
        plan["command"][0],
        plan["physics"],
        estimates,
        require_estimates=bool(plan.get("physics_only")) or generated or policy_requested,
    )
    dump(output / "physics_validation.json", physical)
    report["physics_ok"] = physical["ok"]
    report["ok"] = report["ok"] and physical["ok"]
    if plan.get("structure"):
        observation = load_structure(plan["structure"])
        if sha256(plan["structure"]) != plan["structure_sha256"]:
            raise ValueError("Structure inventory changed after planning")
        structure_report = validate_structure(
            output / "artifacts/model.urdf", observation
        )
        dump(output / "structure_validation.json", structure_report)
        copy_evidence(plan["structure"], output / "structure_evidence")
        report["ok"] = report["ok"] and structure_report["ok"]
        report["structure_ok"] = structure_report["ok"]
        if report["ok"]:
            renderer = Path(
                os.environ.get(
                    "USDCRAFT_PREVIEW_PYTHON", ROOT / ".venv-mujoco-preview/bin/python"
                )
            )
            if not renderer.is_file():
                raise ValueError(
                    "MuJoCo review runtime missing; set USDCRAFT_PREVIEW_PYTHON"
                )
            review_command = [
                str(renderer),
                str(ROOT / "scripts/render_articulation.py"),
                "--urdf",
                str(output / "artifacts/model.urdf"),
                "--structure",
                plan["structure"],
                "--output",
                str(output / "structure_review"),
            ]
            if plan.get("functional_requirements"):
                requirements_path = Path(plan["functional_requirements"])
                load_requirements(requirements_path, plan["structure"])
                if sha256(requirements_path) != plan["functional_requirements_sha256"]:
                    raise ValueError("Functional requirements changed after planning")
                shutil.copy2(requirements_path, output / "functional_requirements.json")
                review_command.extend(
                    ["--requirements", str(output / "functional_requirements.json")]
                )
            for key in ("model", "reasoning"):
                if plan.get("observation_" + key):
                    review_command.extend(["--" + key, plan["observation_" + key]])
            code = run_logged(
                review_command, ROOT, output, "structure_visual_validation"
            )
            report["ok"] = report["structure_ok"] = code == 0
    return report


def execute(plan, *, direct=False, confirm=None, collect_record=None):
    if plan["missing_inputs"] and not collect_record:
        raise ValueError(f"Missing inputs: {plan['missing_inputs']}")
    require_codex_backend(plan["backend"])
    worker_env = worker_environment()
    version = verify_checkout(plan)
    if plan.get("structure"):
        load_structure(plan["structure"])
        if sha256(plan["structure"]) != plan["structure_sha256"]:
            raise ValueError("Structure evidence changed after planning")
    if plan.get("structure_plan"):
        if sha256(plan["structure_plan"]) != plan["structure_plan_sha256"]:
            raise ValueError("Structure-only handoff changed after planning")
    if plan.get("functional_requirements"):
        load_requirements(plan["functional_requirements"], plan["structure"])
        if (
            sha256(plan["functional_requirements"])
            != plan["functional_requirements_sha256"]
        ):
            raise ValueError("Functional requirements changed after planning")
    command = list(plan["command"])
    if direct:
        command.append("--direct")
    if confirm:
        command.extend(["--confirm-reconstruction", confirm])
    # Preserve the official Codex zero-write preflight contract.
    if not direct and not confirm and not collect_record:
        return subprocess.call(command, cwd=plan["repo"], env=worker_env)
    preview_name = (
        "structure_review/handle-motion.mp4"
        if plan.get("structure_profile") == "teapot"
        else "structure_review/interior.mp4"
    )
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "usdcraft_commit": version,
        "plan": plan,
        "mode": "collect" if collect_record else "reconstruct",
        "codex_launcher": worker_env.get("USDCRAFT_CODEX_BIN"),
        "codex_unsandboxed_opt_in": os.environ.get("USDCRAFT_ALLOW_UNSANDBOXED") == "1",
    }
    if not collect_record:
        manifest["input_sha256"] = {
            key: sha256(plan[key]) for key in ("source_mesh", "image")
        }
        if plan.get("structure_plan"):
            manifest["input_sha256"]["structure_plan"] = sha256(plan["structure_plan"])
    if plan.get("structure_plan"):
        shutil.copy2(plan["structure_plan"], output / "structure_plan.json")
    dump(output / "manifest.json", manifest)
    try:
        generated = not collect_record
        if not collect_record:
            dump(output / "command.json", command)
            code = run_logged(command, Path(plan["repo"]), output, "reconstruction", env=worker_env)
            payload = json.loads((output / "reconstruction.stdout.json").read_text())
            manifest["result"] = payload
            if code or payload.get("status") != "reconstruction_ready":
                raise ValueError(
                    f"Reconstruction failed (exit {code}); see reconstruction logs"
                )
            collect_record = payload.get("record_id")
        manifest["record_id"] = collect_record
        # Persist the record id before collection, so a copy/check failure is recoverable.
        dump(output / "manifest.json", manifest)
        report = collect(plan, collect_record, output, generated=generated)
        manifest.update(
            status=(
                "validated"
                if report.get("structure_ok")
                else "physics_validated"
                if plan.get("physics_only") and report.get("physics_ok")
                else "structure_unchecked"
            )
            if report["ok"]
            else "validation_failed",
            hinge_count=len(report["hinges"]),
            hinge_report="hinges.json",
            physics_report="physics_validation.json",
            physics_ok=report["physics_ok"],
            urdf="artifacts/model.urdf",
            usd="artifacts/isaac/model.usdc",
            usdz="artifacts/model.usdz",
            textures="artifacts/textures/manifest.json",
            real_data_accuracy_validated=False,
            structure_report="structure_validation.json"
            if plan.get("structure")
            else None,
            structure_plan="structure_plan.json" if plan.get("structure_plan") else None,
            physics_only=bool(plan.get("physics_only")),
            visual_structure_report="structure_review/review_result.json"
            if (output / "structure_review/review_result.json").is_file()
            else None,
            functional_geometry_report="structure_review/functional_geometry.json"
            if (output / "structure_review/functional_geometry.json").is_file()
            else None,
            preview_video=preview_name if (output / preview_name).is_file() else None,
        )
        return 0 if report["ok"] else 1
    except BaseException as exc:
        manifest.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        dump(output / "manifest.json", manifest)
        print(f"Manifest: {output / 'manifest.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--repair-from",
        type=Path,
        help="Use a failed run's automatic structure review as author feedback",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        choices=range(3),
        default=1,
        help="Additional automatic reconstruction attempts after a structure failure (0..2)",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--plan",
        action="store_true",
        help="Check config and paths; no writes or model calls",
    )
    modes.add_argument(
        "--direct",
        action="store_true",
        help="Execute Codex directly, without preflight",
    )
    modes.add_argument(
        "--confirm", help="Execute Codex with the official preflight fingerprint"
    )
    modes.add_argument(
        "--collect",
        metavar="RECORD_ID",
        help="Validate/copy an existing record without an agent run",
    )
    args = parser.parse_args()
    plan = build_plan(args.config)
    if args.repair_from:
        plan = repair_plan(plan, args.repair_from)
    if args.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0 if plan["input_ready"] else 2
    code = execute(
        plan, direct=args.direct, confirm=args.confirm, collect_record=args.collect
    )
    if args.direct:
        initial_output = Path(plan["output"])
        attempts = [{"output": plan["output"], "exit_code": code}]
        for index in range(1, args.max_repairs + 1):
            if code == 0 or not structure_feedback(Path(plan["output"])):
                break
            failed_output = Path(plan["output"])
            plan = {
                **plan,
                "output": str(
                    initial_output.with_name(initial_output.name + f"-repair{index}")
                ),
            }
            plan = repair_plan(plan, failed_output)
            code = execute(plan, direct=args.direct)
            attempts.append({"output": plan["output"], "exit_code": code})
        if len(attempts) > 1:
            dump(
                initial_output / "attempts.json",
                {
                    "attempts": attempts,
                    "accepted_output": plan["output"] if code == 0 else None,
                },
            )
    return code


def structure_feedback(output):
    for name in ("structure_review/review_result.json", "structure_validation.json"):
        path = output / name
        if path.is_file():
            report = json.loads(path.read_text())
            if report.get("ok") is False:
                return path, report
    return None


def repair_plan(plan, failed_output):
    failed_output = Path(failed_output).resolve()
    feedback = structure_feedback(failed_output)
    if not feedback:
        raise ValueError("No failed automatic structure review to repair")
    manifest = json.loads((failed_output / "manifest.json").read_text())
    previous = manifest["plan"]
    source_hash = manifest.get("input_sha256", {}).get("source_mesh")
    if not source_hash:
        # Collected runs have no generation input hashes. Use the immutable
        # official provenance, not the current bytes at the old source path.
        record = failed_output / "record/record.json"
        if record.is_file():
            evidence = json.loads(record.read_text()).get("evidence", {})
            source_hash = next(
                (
                    entry.get("sha256")
                    for entry in evidence.get("host_preprocessing_inputs", [])
                    if entry.get("key") == "original_source"
                ),
                None,
            )
    if (
        not plan.get("structure_sha256")
        or plan["structure_sha256"] != previous.get("structure_sha256")
        or not source_hash
        or sha256(plan["source_mesh"]) != source_hash
    ):
        raise ValueError(
            "Repair evidence must match the reviewed episode and source mesh"
        )
    path, report = feedback
    addition = (
        " AUTOMATIC RECONSTRUCTION FEEDBACK from the previous attempt: "
        + json.dumps(report, ensure_ascii=False)
        + " Correct these visible structural failures using the attached raw views. "
        "Names alone do not satisfy the requirement. Restore the observed geometry, "
        "placement, attachment and topology rather than cosmetic substitutes. "
        "Do not add category-template parts or remove observed "
        "parts or relax validation. Keep all other inventory components. "
        + (
            "Preserve the seated lid and the open bail shape, with collision-clear bail motion. "
            if plan.get("structure_profile") == "teapot"
            else "Keep a hollow cavity and collision-clear door motion. "
        )
        + "Record unresolved geometry explicitly."
    )
    command = list(plan["command"])
    for i, argument in enumerate(command):
        if argument.startswith("--guidance="):
            command[i] += addition
            break
    else:
        command.append("--guidance=" + addition.strip())
    return {
        **plan,
        "command": command,
        "repair_feedback": {"path": str(path), "sha256": sha256(path)},
    }


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"USDCraft error: {exc}", file=sys.stderr)
        sys.exit(1)
