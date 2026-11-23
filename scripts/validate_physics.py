"""Guide real-world physics estimation and audit exported USDCraft values."""

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

GUIDANCE_MARKER = "Real-world physics estimation requirements"
ESTIMATES_FILE = "physics_estimates.json"
SOURCE_TYPES = {"measured", "specification", "calculated", "estimated"}
GUIDANCE = f"""
{GUIDANCE_MARKER}:
- Keep every physical parameter within a plausible range for this specific real object, part,
  contact pair or mechanism. Start with supplied measurements and exact-model specifications.
  For missing values use observable construction, calibrated dimensions and motion, or a cited
  like-for-like reference. Explain the match in size, load condition, construction or mechanism.
  An uncalibrated mesh has no measured physical scale; a still image does not measure density,
  friction, damping or joint resistance.
- Identify the likely material and construction per part. Base mass, centre of mass and inertia on
  realistic material volumes, measured mass or matching specifications. Account for cavities,
  wall thickness, contents and assemblies. Never use a filled outer envelope for a hollow body.
  Check total versus part masses and the resulting order of magnitude before export.
- Treat surface friction as a property of the two contact materials and their condition. Treat joint
  breakaway resistance, damping, travel and effort separately, using observed or documented
  mechanism features. If evidence is indirect, mark the value as estimated and state the
  assumption. Leave optional unsupported values unspecified. Never present estimates as measured.
- Write author_feedback/{ESTIMATES_FILE} as a JSON object keyed by parameter. Each entry has
  exactly value (number), units (string), range ([min,max], same units), source (one of
  measured/specification/calculated/estimated), and evidence (a concrete source or rationale).
  Ranges must be supported by the cited evidence, not chosen after the fact to surround the value.
  Use SI units: kg, m, kg*m^2, rad, m/s, rad/s, N, N*m, N*s/m, N*m*s/rad, kg/m^3, or 1
  (dimensionless). Required keys are total_mass_kg, links.<URDF link>.mass_kg for each exported mass,
  links.<URDF link>.<com_x_m|com_y_m|com_z_m> for an authored inertial origin,
  links.<URDF link>.<ixx|ixy|ixz|iyy|iyz|izz>_kg_m2 for an authored inertia tensor,
  joints.<URDF joint>.<lower|upper|effort|velocity|friction|damping> for each exported attribute,
  and materials.<USD prim name>.<static_friction|dynamic_friction|restitution|density_kg_m3>
  for each authored material attribute. Also document other numerical estimates that drive those
  outputs (e.g. assumed scale, density and wall thickness) under descriptive keys.
  For direct measurements and exact specifications a [value,value] range is acceptable.
  Keep material identification and evidence in the related density, mass or surface friction
  records. Update the report after the final compile so it agrees with the exported model.
""".strip()

MATERIAL_ATTRIBUTES = {
    "static_friction": "GetStaticFrictionAttr",
    "dynamic_friction": "GetDynamicFrictionAttr",
    "restitution": "GetRestitutionAttr",
    "density_kg_m3": "GetDensityAttr",
}


def is_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def valid_interval(interval):
    return (
        isinstance(interval, list)
        and len(interval) == 2
        and all(is_number(value) for value in interval)
        and interval[0] <= interval[1]
    )


def physics_options(config):
    if not isinstance(config, dict) or config.keys() - {"evidence", "bounds"}:
        raise ValueError("physics accepts only evidence and bounds")
    evidence, bounds = config.get("evidence", []), config.get("bounds", {})
    if not isinstance(evidence, list) or any(not is_text(item) for item in evidence):
        raise ValueError("physics.evidence must be a list of non-empty strings")
    if not isinstance(bounds, dict) or any(
        not is_text(key) or not valid_interval(interval)
        for key, interval in bounds.items()
    ):
        raise ValueError(
            "physics.bounds must map exported parameter keys to finite [min,max] intervals"
        )
    return {"evidence": evidence, "bounds": bounds}


def author_physics_guidance(options):
    guidance = [GUIDANCE]
    if options["evidence"]:
        guidance.append(
            "Provided object evidence: "
            + json.dumps(options["evidence"], ensure_ascii=False)
        )
    if options["bounds"]:
        guidance.append(
            "Mandatory object-specific bounds in SI (inclusive); do not change them: "
            + json.dumps(options["bounds"])
        )
    return "\n".join(guidance)


def record_estimates(record):
    """Read the location archived by the pinned USDCraft record writer."""
    metadata = record / "record.json"
    if not metadata.is_file():
        return None, False
    artifacts = json.loads(metadata.read_text())["artifacts"]
    traces = (record / artifacts["traces_dir"]).resolve()
    reconstruction = (record / artifacts["reconstruction_json"]).resolve()
    if not all(
        path.is_relative_to(record.resolve()) for path in (traces, reconstruction)
    ):
        raise ValueError("Non-local physics evidence in record metadata")
    info = json.loads(reconstruction.read_text())
    original_guidance = info["input"].get("guidance") or ""
    path = traces / "author_feedback" / ESTIMATES_FILE
    return (path if path.is_file() else None), GUIDANCE_MARKER in original_guidance


def urdf_values(path):
    robot = ET.parse(path).getroot()
    values, units, masses = {}, {}, []
    for link in robot.findall("link"):
        prefix = f"links.{link.attrib['name']}"
        mass = link.find("inertial/mass")
        if mass is not None:
            value = float(mass.attrib["value"])
            values[f"{prefix}.mass_kg"] = value
            units[f"{prefix}.mass_kg"] = "kg"
            masses.append(value)
        origin = link.find("inertial/origin")
        if origin is not None and "xyz" in origin.attrib:
            for axis, component in zip(
                "xyz", origin.attrib["xyz"].split(), strict=True
            ):
                key = f"{prefix}.com_{axis}_m"
                values[key], units[key] = float(component), "m"
        inertia = link.find("inertial/inertia")
        if inertia is not None:
            for component in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                key = f"{prefix}.{component}_kg_m2"
                values[key], units[key] = float(inertia.attrib[component]), "kg*m^2"
    if masses and all(math.isfinite(value) for value in masses):
        values["total_mass_kg"], units["total_mass_kg"] = sum(masses), "kg"
    for joint in robot.findall("joint"):
        name = joint.attrib["name"]
        linear = joint.get("type") == "prismatic"
        length, force = ("m", "N") if linear else ("rad", "N*m")
        joint_units = {
            "lower": length,
            "upper": length,
            "velocity": length + "/s",
            "effort": force,
            "friction": force,
            "damping": force + "*s/" + length,
        }
        for section, fields in (
            ("limit", ("lower", "upper", "effort", "velocity")),
            ("dynamics", ("friction", "damping")),
        ):
            element = joint.find(section)
            if element is not None:
                for field in fields:
                    if field in element.attrib:
                        key = f"joints.{name}.{field}"
                        values[key], units[key] = (
                            float(element.attrib[field]),
                            joint_units[field],
                        )
    return values, units


def usd_material_values(path):
    # Only this operation needs the official runtime with OpenUSD installed.
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    values = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.MaterialAPI):
            continue
        api = UsdPhysics.MaterialAPI(prim)
        for field, getter in MATERIAL_ATTRIBUTES.items():
            attribute = getattr(api, getter)()
            if attribute.HasAuthoredValueOpinion():
                key = f"materials.{prim.GetName()}.{field}"
                if key in values:
                    raise ValueError(
                        f"Non-unique USD physics material name: {prim.GetName()}"
                    )
                values[key] = float(attribute.Get())
    return values


def same_value(left, right):
    # URDF mass and dynamics are serialized with limited significant digits.
    return math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-12)


def in_interval(value, interval):
    low, high = interval
    return (value >= low or same_value(value, low)) and (
        value <= high or same_value(value, high)
    )


def validate_physics(artifacts, python, options, estimates_path, *, require_estimates):
    errors = []
    values, units = urdf_values(artifacts / "model.urdf")
    bounds = options["bounds"]
    material_checks = (
        require_estimates
        or estimates_path is not None
        or any(key.startswith("materials.") for key in bounds)
    )
    if material_checks:
        result = subprocess.check_output(
            [
                python,
                str(Path(__file__).resolve()),
                str(artifacts / "isaac/model.usdc"),
            ],
            text=True,
        )
        materials = json.loads(result)
        values.update(materials)
        units.update(
            {
                key: "kg/m^3" if key.endswith(".density_kg_m3") else "1"
                for key in materials
            }
        )

    for key, value in list(values.items()):
        if not is_number(value):
            errors.append(f"{key}: non-finite export value")
            del values[key]  # Keep the report JSON serializable.
            continue
        kind = key.rsplit(".", 1)[-1]
        if (kind.endswith("mass_kg") or kind == "density_kg_m3") and value <= 0:
            errors.append(f"{key}: expected a positive value")
        elif (
            kind in {"damping", "friction", "static_friction", "dynamic_friction"}
            and value < 0
        ):
            errors.append(f"{key}: expected a non-negative value")
        elif kind == "restitution" and not 0 <= value <= 1:
            errors.append(f"{key}: expected restitution in [0,1]")
        if kind == "dynamic_friction":
            static_key = key.rsplit(".", 1)[0] + ".static_friction"
            if static_key in values and value > values[static_key]:
                errors.append(f"{key}: dynamic friction exceeds static friction")
    for key, interval in bounds.items():
        if key not in values:
            errors.append(f"{key}: configured bound has no matching exported field")
        elif not in_interval(values[key], interval):
            errors.append(
                f"{key}: {values[key]} is outside configured bounds {interval}"
            )

    estimates, valid_estimates = {}, {}
    if estimates_path is None:
        if require_estimates:
            errors.append(f"Missing author_feedback/{ESTIMATES_FILE}")
    else:
        try:
            estimates = json.loads(estimates_path.read_text())
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot read {ESTIMATES_FILE}: {exc}")
        if not isinstance(estimates, dict):
            errors.append(f"{ESTIMATES_FILE}: expected an object")
            estimates = {}
        for key in sorted(values.keys() - estimates.keys()):
            errors.append(f"{key}: missing estimate source and range")
        for key, item in estimates.items():
            valid = (
                isinstance(item, dict)
                and set(item) == {"value", "units", "range", "source", "evidence"}
                and is_number(item["value"])
                and is_text(item["units"])
                and valid_interval(item["range"])
                and is_text(item["source"])
                and item["source"] in SOURCE_TYPES
                and is_text(item["evidence"])
            )
            if not valid:
                errors.append(f"{key}: invalid estimate entry")
                continue
            valid_estimates[key] = item
            if key in values and item["units"] != units[key]:
                errors.append(f"{key}: expected units {units[key]}")
            if not in_interval(item["value"], item["range"]):
                errors.append(f"{key}: reported value is outside its documented range")
            if key in values and not same_value(item["value"], values[key]):
                errors.append(
                    f"{key}: estimate value disagrees with exported value {values[key]}"
                )
    return {
        "ok": not errors,
        "errors": errors,
        "export_values": values,
        "export_units": {key: units[key] for key in values},
        "configured_bounds": bounds,
        "provided_evidence": options["evidence"],
        "estimate_evidence": "present"
        if estimates_path is not None
        else "not_recorded",
        "estimates_required": require_estimates,
        "estimates": valid_estimates,
        "report_only_keys": sorted(estimates.keys() - values.keys()),
        "scope": "Checks exported values and documented range/source entries. Does not independently verify their real-world evidence.",
    }


if __name__ == "__main__":
    print(json.dumps(usd_material_values(Path(sys.argv[1]))))
