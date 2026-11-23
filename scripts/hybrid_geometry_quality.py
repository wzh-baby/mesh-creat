"""Non-deforming geometry gate between SAM3D and USDCraft.

Checks are explicit, observation-backed hypotheses, not automatic semantic
recognition. Ratios avoid pretending the nominal model scale is measured.
Ray spans measure a panel's outer envelope, NOT material thickness in a cavity.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import trimesh

from hybrid_multiview import appearance_mode, align_surface, verify_generation, check_plan
from hybrid_surface import ray_scene
from sam3d_common import digest


def aggregate(checks):
    statuses = {c['status'] for c in checks}
    return 'failed' if 'failed' in statuses else 'insufficient_evidence' if 'insufficient_evidence' in statuses else 'passed'


def result(name, status, **kwargs):
    return dict(name=name, status=status, **kwargs)


def region_rays(mesh, scene, axis, region, sign=-1, samples=25):
    """Cast a fixed grid from outside the aligned mesh into a normalized ROI."""
    from open3d import core
    region = np.asarray(region, float)
    if region.shape != (2, 2) or not np.isfinite(region).all() or np.any(region < 0) or np.any(region > 1) or np.any(region[1] <= region[0]):
        raise ValueError('region must be [[u_min,v_min],[u_max,v_max]] within [0,1]')
    transverse = [i for i in range(3) if i != axis]
    uv = np.stack(np.meshgrid(*[np.linspace(region[0, i], region[1, i], samples) for i in range(2)]), -1).reshape(-1, 2)
    origin = np.zeros((len(uv), 3))
    origin[:, transverse] = mesh.bounds[0, transverse] + uv * mesh.extents[transverse]
    margin = max(float(mesh.extents.max()), 1e-3)
    origin[:, axis] = mesh.bounds[0 if sign == -1 else 1, axis] + sign * margin
    directions = np.zeros_like(origin); directions[:, axis] = -sign
    hits = scene.cast_rays(core.Tensor(np.c_[origin, directions].astype('float32')))['t_hit'].numpy()
    return origin[:, axis] - sign * hits, np.isfinite(hits)


def measure(mesh, scene, spec):
    axis, ref = spec['axis'], spec['reference_axis']
    if type(axis) is not int or type(ref) is not int or axis not in (0, 1, 2) or ref not in (0, 1, 2) or axis == ref:
        raise ValueError('measurement and reference axes must be distinct axes 0..2')
    denominator = float(mesh.extents[ref])
    if denominator <= 0:
        raise ValueError('degenerate reference extent')
    if spec['kind'] == 'extent_ratio':
        return dict(value=float(mesh.extents[axis] / denominator), coverage=1.0)
    sign = spec.get('front_sign', -1)
    if sign not in (-1, 1):
        raise ValueError('front_sign must be -1 or 1')
    front, valid = region_rays(mesh, scene, axis, spec['region'], sign)
    if spec['kind'] == 'panel_thickness_ratio':
        back, valid_back = region_rays(mesh, scene, axis, spec['region'], -sign)
        valid &= valid_back
        values = np.abs(back[valid] - front[valid])
        if not len(values):
            return dict(value=None, coverage=0.0)
        return dict(value=float(np.quantile(values, .9) / denominator),
                    median_ratio=float(np.median(values) / denominator),
                    p90_span_m_nominal=float(np.quantile(values, .9)), coverage=float(valid.mean()),
                    method='p90 of bidirectional outer spans in body-only ROI; excludes configured handle region')
    if spec['kind'] not in ('protrusion_ratio', 'recess_ratio'):
        raise ValueError('unsupported geometric check kind')
    reference, ref_valid = region_rays(mesh, scene, axis, spec['reference_region'], sign)
    coverage = min(float(valid.mean()), float(ref_valid.mean()))
    if not valid.any() or not ref_valid.any():
        return dict(value=None, coverage=coverage)
    delta = sign * (np.median(front[valid]) - np.median(reference[ref_valid]))
    if spec['kind'] == 'recess_ratio':
        delta = -delta
    return dict(value=float(delta / denominator), coverage=coverage,
                method='median surface offset against adjacent reference ROI; does not verify semantic identity or under-handle clearance')


def audit_part(mesh, policy, source_views):
    checks = []
    topology = mesh.copy(); topology.merge_vertices(merge_tex=True, merge_norm=True)
    components = topology.split(only_watertight=False) if len(topology.faces) else []
    # A rigid link can intentionally contain several disconnected closed
    # solids, such as a cabinet carcass made from six panels.  The previous
    # single ``is_watertight`` check rejected that valid multi-solid link.
    healthy = bool(
        len(mesh.faces)
        and np.isfinite(mesh.vertices).all()
        and components
        and all(component.is_watertight for component in components)
    )
    checks.append(result('closed_finite_mesh', 'passed' if healthy else 'failed'))
    if not policy:
        checks.append(result('measurement_policy', 'insufficient_evidence', reason='Missing dimension/detail checks; topology alone cannot approve appearance.'))
        return checks
    specs = policy.get('checks', [])
    if not any(s.get('kind') in ('panel_thickness_ratio', 'extent_ratio') for s in specs):
        checks.append(result('dimensions', 'insufficient_evidence', reason='No thickness or proportion check specified.'))
    if not any(s.get('kind') in ('protrusion_ratio', 'recess_ratio') for s in specs):
        # An explicit reason is needed when there are no relevant geometric details.
        reason = policy.get('no_required_details_reason')
        checks.append(result('detail_coverage', 'passed' if reason else 'insufficient_evidence', reason=reason or 'No required detail checks specified.'))
    scene = ray_scene(mesh.vertices, mesh.faces) if healthy else None
    for spec in specs:
        name = spec.get('name', 'unnamed')
        evidence = spec.get('evidence', {})
        ids = evidence.get('view_ids', [])
        evidence_ok = (evidence.get('kind') in ('visual_prior', 'calibrated_measurement') and
                       bool(evidence.get('basis')) and bool(ids) and all(i in source_views for i in ids))
        if evidence.get('kind') == 'calibrated_measurement':
            # This gate cannot authenticate camera/depth measurements by accepting a label.
            evidence_ok = False
        if not evidence_ok:
            checks.append(result(name, 'insufficient_evidence', reason='Missing source views/basis, or unimplemented calibrated-measurement validation.', evidence=evidence))
            continue
        try:
            limits = np.asarray(spec['range'], float)
            min_coverage = float(spec.get('min_coverage', .9))
            if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1] or not .5 <= min_coverage <= 1:
                raise ValueError('invalid limits or minimum ray coverage')
            if scene is None:
                raise ValueError('invalid/open mesh cannot support reliable solid measurements')
            metrics = measure(mesh, scene, spec)
            status = ('insufficient_evidence' if metrics['value'] is None or metrics['coverage'] < min_coverage else
                      'passed' if limits[0] <= metrics['value'] <= limits[1] else 'failed')
            checks.append(result(name, status, kind=spec['kind'], limits=limits.tolist(), evidence=evidence,
                                 measurement_spec=spec, **metrics))
        except (KeyError, ValueError, TypeError) as exc:
            checks.append(result(name, 'insufficient_evidence', reason=str(exc)))
    return checks


def audit(config, base, surfaces=None, stage='generated_parts'):
    """Always report missing checks; articulated multiview assets fail closed."""
    required = (config.get('appearance_pipeline', 'multiview') != 'legacy_mesh' and
                any(j.get('type') in ('revolute', 'prismatic') for j in config.get('joints', [])))
    parts = []
    per_part = appearance_mode(config) == 'per_part'
    for part in config['parts']:
        entry = part if per_part else config
        path = (base / entry['visual_source' if per_part else 'source_mesh']).resolve()
        if surfaces is None:
            mesh = trimesh.load_scene(path, process=False).to_mesh()
            mesh.apply_transform(np.asarray(entry['visual_to_asset' if per_part else 'source_to_asset']))
        else:
            mesh = surfaces[part['name']]
        views = {}
        if entry.get('multiview'):
            cfg = (base / entry['multiview']['config']).resolve()
            _, observations = check_plan(cfg)
            for v in observations:
                if v['weight'] <= 0:
                    continue
                # Actual input hashes are preserved; visibility is NOT inferred from view count.
                views[v['id']] = dict(rgb=str((cfg.parent/v['rgb']).resolve()),
                                      mask=str((cfg.parent/v['mask']).resolve()),
                                      weight=v['weight'], touches_image_border=v['touches_image_border'],
                                      rgb_sha256=digest((cfg.parent/v['rgb']).resolve()),
                                      mask_sha256=digest((cfg.parent/v['mask']).resolve()))
        # Whole-object structure compilation can use the raw RGB evidence
        # without rerunning SAM3D. These records keep checks tied to source
        # episode images and their masks.
        for record in entry.get('evidence_views', []):
            view_id = record.get('id')
            if not view_id:
                continue
            rgb_value = record.get('rgb')
            if not rgb_value:
                continue
            rgb = Path(rgb_value).resolve() if Path(rgb_value).is_absolute() else (base / rgb_value).resolve()
            mask_value = record.get('mask')
            mask = None if not mask_value else (Path(mask_value).resolve() if Path(mask_value).is_absolute() else (base / mask_value).resolve())
            if not rgb.is_file() or (mask is not None and not mask.is_file()):
                continue
            views[view_id] = dict(
                rgb=str(rgb),
                mask=None if mask is None else str(mask),
                weight=float(record.get('weight', 1.0)),
                state=record.get('state'),
                raw_frame=record.get('raw_frame'),
                rgb_sha256=digest(rgb),
                mask_sha256=None if mask is None else digest(mask),
                source_hdf5=record.get('source_hdf5') or config.get('source_hdf5'),
            )
        checks = audit_part(mesh, part.get('geometry_quality'), views)
        parts.append(dict(part=part['name'], mesh_sha256=digest(path), extents_m_nominal=mesh.extents.tolist(),
                          status=aggregate(checks), checks=checks, source_views=views))
    status = aggregate(parts)
    # Explicit checks fail for rigid/legacy too; absent policies only mandate a stop for articulated multiview.
    blocked = status == 'failed' or (required and status != 'passed')
    return dict(schema_version=1, stage=stage, status=status, blocks_assembly=blocked, required=required,
                parts=parts, geometry_modified=False,
                scope='Configured geometric hypotheses only. Ratios and manually specified ROIs/limits are visual priors, not recovered metric truth. No automatic semantic recognition, camera reprojection, or handle-clearance validation.',
                next_action='inspect masks and side views; revise evidence or regenerate affected component; never auto-flatten' if blocked else 'continue with recorded limitations')


def enforce(config, base, output, surfaces=None, stage='generated_parts'):
    report = audit(config, base, surfaces, stage)
    path = output.parent / (output.name + '.' + stage + '.quality.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    if report['blocks_assembly']:
        raise ValueError(f'Geometry quality gate: {report["status"]}; assembly/export stopped. Report: {path}')
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--generated-root', type=Path, help='Existing verified multiview results; does not run generation.')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    base = args.config.resolve().parent
    config = copy.deepcopy(json.loads(args.config.read_text()))
    output = (base/config['output']).resolve()
    folder = args.generated_root or output.parent/(output.name+'-sam3d')
    per_part = appearance_mode(config) == 'per_part'
    for entry in config['parts'] if per_part else [config]:
        spec = entry['multiview']
        mesh, _ = verify_generation(folder/(entry['name'] if per_part else 'whole'), (base/spec['config']).resolve(), spec)
        entry['visual_source' if per_part else 'source_mesh'] = str(mesh)
        settings = entry.get('visual_alignment' if per_part else 'source_alignment')
        if settings:
            entry['visual_to_asset' if per_part else 'source_to_asset'] = align_surface(mesh, settings)
    report = audit(config, base)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'], blocks_assembly=report['blocks_assembly'], report=str(args.report))))
    raise SystemExit(2 if report['blocks_assembly'] else 0)


if __name__ == '__main__':
    main()
