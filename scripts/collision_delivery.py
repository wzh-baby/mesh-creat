"""Export a portable geometry asset after the MuJoCo collision gate passes."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from raw_stage_cache import read
from sam3d_common import digest
from tracking_spec import write_json

REQUIRED_FILES = {"visual.glb", "structure_plan.json", "collision_plan.json",
                  "validation.json", "interaction_validation.json"}


def export_visual(source, destination):
    if source.suffix.lower() == ".glb":
        shutil.copyfile(source, destination)
    else:
        import trimesh
        trimesh.load_scene(source, process=False).export(destination)


def export_textures(asset):
    import trimesh

    seen = set()
    textures = asset / "textures"
    for path in sorted(asset.rglob("*.glb")):
        scene = trimesh.load_scene(path, process=False)
        for mesh in scene.geometry.values():
            material = getattr(mesh.visual, "material", None)
            image = getattr(material, "baseColorTexture", None)
            if image is None:
                image = getattr(material, "image", None)
            if image is None:
                continue
            image = image.convert("RGBA")
            key = (image.size, hashlib.sha256(image.tobytes()).digest())
            if key not in seen:
                textures.mkdir(exist_ok=True)
                image.save(textures / f"basecolor-{len(seen):03d}.png")
                seen.add(key)


def export_asset(plan_path, interaction, asset, metadata=()):
    manifest = read(interaction / "manifest.json")
    if manifest["status"] != "interaction_ready":
        raise ValueError("Collision validation has not passed")
    report = interaction / manifest["validation"]
    if read(report)["status"] != "passed":
        raise ValueError("Collision validation has not passed")
    collision = interaction / manifest["collision"]
    inventory = collision / "collision_plan.json"
    if digest(inventory) != manifest.get("collision_plan_sha256"):
        raise ValueError("Collision inventory is missing a matching validation checksum")
    compiled = read(inventory)
    if digest(plan_path) != compiled["source_structure_plan_sha256"]:
        raise ValueError("Structure plan changed after collision validation")

    plan = read(plan_path)
    records = {part["name"]: part for part in compiled["parts"]}
    asset.mkdir(parents=True)
    assembled = plan_path.parent / plan["assembled_visual"]
    export_visual(assembled, asset / "visual.glb")
    portable = {key: plan[key] for key in ("schema_version", "name", "mode", "root", "frame",
                                          "joints", "joint_frame", "base_mode", "open_positions",
                                          "interaction_tolerances") if key in plan}
    portable.update(assembled_visual="visual.glb", parts=[])
    portable_collision = dict(mode=compiled["mode"], parts=[])

    def copy_collision(path, expected=None):
        source = collision / path
        if expected and digest(source) != expected:
            raise ValueError(f"Collision mesh changed after validation: {path}")
        relative = Path("collision") / path
        target = asset / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return relative.as_posix()

    for part in plan["parts"]:
        name = part["name"]
        record = records[name]
        source = plan_path.parent / part["visual"]
        if digest(source) != record["source_visual_sha256"]:
            raise ValueError(f"Visual mesh changed after collision validation: {name}")
        visual = "visual.glb"
        if source.resolve() != assembled.resolve():
            visual = f"parts/{name}.glb"
            (asset / "parts").mkdir(exist_ok=True)
            export_visual(source, asset / visual)
        paths = record.get("components")
        if paths is None:  # geometry_aligned mode stores verified numbered meshes beside the source OBJ.
            paths = [{"path": str(Path(record["collision"]).with_name(f"convex-{i:03d}.obj"))}
                     for i in range(record["convex_component_count"])]
        components = [copy_collision(item["path"], item.get("sha256")) for item in paths]
        mesh = copy_collision(record["collision"], record["collision_sha256"])
        portable["parts"].append(dict(name=name, visual=visual, rest_transform=part["rest_transform"]))
        portable_collision["parts"].append(dict(name=name, collision=mesh, components=components or [mesh]))
    write_json(asset / "structure_plan.json", portable)
    write_json(asset / "collision_plan.json", portable_collision)
    write_json(asset / "validation.json", {"collision": "passed", "physics_estimation": "skipped"})
    shutil.copyfile(report, asset / "interaction_validation.json")

    for path in metadata:
        if path.is_file():
            shutil.copyfile(path, asset / path.name)
    if assembled.name == "visual.glb":
        for name in ("visual.obj", "visual.obj.mtl", "visual.png"):
            path = assembled.with_name(name)
            if path.is_file():
                shutil.copyfile(path, asset / name)
    if not (asset / "visual.png").is_file() or len(portable["parts"]) > 1:
        export_textures(asset)


def publish_archive(plan, interaction, archive):
    from asset_delivery import write_object_archive

    with TemporaryDirectory() as tmp:
        asset = Path(tmp) / "asset"
        export_asset(plan, interaction, asset)
        members = {p.relative_to(asset).as_posix(): digest(p) for p in asset.rglob("*") if p.is_file()}
        write_object_archive(asset, members, archive, read(plan)["name"], True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("interaction", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    publish_archive(args.plan, args.interaction, args.archive)
