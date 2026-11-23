"""Run the repository's multiview generator and verify its evidence before physics."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from multiview_inputs import load_views
from sam3d_common import digest

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ('run_sam3d_multiview.py','multiview_inputs.py','multiview_fusion.py','sam3d_common.py')
STRUCTURAL_RELATIONS = {'revolute', 'prismatic', 'screw', 'thread'}


def appearance_mode(config):
    # Appearance is reconstructed once for the complete object.  Structural
    # relations are compiled after that surface exists, so a handle, pump
    # head, button, or thin hinge detail cannot disappear just because the
    # object has more than one moving part.  ``per_part`` remains an explicit
    # legacy/fallback mode for configs that opt into it deliberately.
    return config.get('visual_mode', 'whole')


def validate_contract(config):
    pipeline = config.get('appearance_pipeline', 'multiview')
    if pipeline not in ('multiview', 'legacy_mesh'):
        raise ValueError('Unknown appearance_pipeline')
    if pipeline == 'legacy_mesh':
        return
    entries = [config] if appearance_mode(config) == 'whole' else config['parts']
    for entry in entries:
        spec=entry.get('multiview')
        if not isinstance(spec,dict) or not spec.get('config') or not spec.get('anchor') or type(spec.get('seed')) is not int:
            raise ValueError('Multiview appearance requires config, explicit anchor and seed; a bare mesh is not multiview evidence.')
        if spec.get('mode','consensus') != 'consensus':
            raise ValueError('Hybrid multiview requires consensus generation; single-view fallback is disabled.')


def check_plan(config_path):
    config, views = load_views(config_path)
    options = config.get('fusion', {})
    if options.get('strength',.8)<=0 or options.get('early_fraction',.6)<=0:
        raise ValueError('Multiview fusion must be enabled.')
    stages=config.get('fusion_stages',['ss','slat'])
    if set(stages) != {'ss','slat'} or len(stages)!=2:
        raise ValueError('Hybrid multiview requires both structure and shape fusion.')
    if len({v['input_sha256']['rgb'] for v in views if v['weight']>0})<2:
        raise ValueError('At least two distinct usable RGB observations are required.')
    return config, views


def verify_generation(folder, config_path, spec):
    """Reject stale inputs, changed source code, single-view runs and empty traces."""
    requested, views = check_plan(config_path)
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest.get('workflow')!='multiview' or manifest.get('config_sha256')!=digest(config_path):
        raise ValueError('Generation manifest is not the requested multiview config.')
    expected_runs=len(manifest.get('anchor_trials',[]))*len(requested.get('seeds',[42]))
    if manifest.get('modes')!=['consensus'] or len(manifest.get('runs',[]))!=expected_runs or expected_runs==0:
        raise ValueError('Multiview generation is incomplete or contains unexpected modes.')
    for name in IMPLEMENTATION:
        if manifest.get('implementation_sha256',{}).get(name)!=digest(ROOT/'scripts'/name):
            raise ValueError(f'Multiview implementation changed: {name}; regenerate into a new output.')
    expected={v['id']:v['input_sha256'] for v in views}
    recorded={v['id']:v['input_sha256'] for v in manifest['views']}
    if expected!=recorded:
        raise ValueError('Multiview image/mask evidence changed; cached output is stale.')
    candidates=[r for r in manifest['runs'] if r.get('anchor')==spec['anchor'] and r.get('seed')==spec['seed'] and r.get('mode')=='consensus']
    if len(candidates)!=1:
        raise ValueError('The explicitly selected anchor/seed was not generated uniquely.')
    selected=candidates[0]
    # Derive the child path from validated IDs instead of trusting a manifest path.
    dest=folder
    if len(manifest['anchor_trials'])>1:dest=dest/('anchor-'+spec['anchor'])
    dest=dest/f"consensus-seed{spec['seed']}"
    run=json.loads((dest/'run.json').read_text())
    for key in ('anchor','seed','mode','status','mesh_sha256'):
        if run.get(key)!=selected.get(key):raise ValueError('Run/manifest disagreement: '+key)
    if run.get('status')!='generated_not_structure_verified' or run.get('geometry_post_optimization') is not False:
        raise ValueError('Incomplete or post-deformed generation is not accepted.')
    gap_completion = run.get('gap_completion', {})
    if gap_completion.get('status') not in ('already_closed', 'repaired') or not run.get('watertight', False):
        raise ValueError('SAM3D gap completion is missing or did not produce a closed surface.')
    if {v['id']:v['input_sha256'] for v in run['views']}!=expected:
        raise ValueError('Selected run did not consume the declared views.')
    if sum(v.get('weight',0)>0 for v in run['views'])<2:
        raise ValueError('Selected run has fewer than two active views.')
    mesh=dest/'mesh.glb'
    if digest(mesh)!=run['mesh_sha256']:
        raise ValueError('Generated mesh hash mismatch.')
    trace=json.loads((dest/'fusion_trace.json').read_text())
    counts={}
    for stage in ('ss','slat'):
        active=[r for r in trace.get(stage,[]) if r.get('helper_fusion') and np.isfinite(r.get('relative_update',float('nan'))) and r.get('relative_update',0)>0]
        if not active:raise ValueError(f'No effective auxiliary-view fusion in {stage}.')
        counts[stage]=len(active)
    evidence=dict(workflow='multiview',mode='consensus',selection='explicit configured anchor and seed; no single-view fallback',
                  config=str(config_path), config_sha256=digest(config_path), manifest=str(folder/'manifest.json'),
                  manifest_sha256=digest(folder/'manifest.json'), run_sha256=digest(dest/'run.json'),
                  fusion_trace_sha256=digest(dest/'fusion_trace.json'), mesh_sha256=run['mesh_sha256'],
                  anchor=run['anchor'],seed=run['seed'],views=run['views'],view_count=len(run['views']),
                  gap_completion=gap_completion,
                  effective_fusion_steps=counts, implementation_sha256=manifest['implementation_sha256'],
                  seconds=run['seconds'],peak_gpu_gb=run['peak_gpu_gb'],geometry_post_optimization=False)
    return mesh,evidence


def align_surface(mesh_path, settings):
    import trimesh
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_euler('xyz',settings['rotation_rpy']).as_matrix()
    mesh=trimesh.load_scene(mesh_path,process=False).to_mesh()
    points=mesh.vertices@rotation.T
    axis=settings['dimension_axis']; dimension=settings['dimension_m']
    if axis not in (0,1,2) or not np.isfinite(dimension) or dimension<=0:
        raise ValueError('Invalid nominal alignment dimension.')
    scale=dimension/np.ptp(points[:,axis])
    if not np.isfinite(scale) or scale<=0:raise ValueError('Degenerate generated extent.')
    center=(points.min(0)+points.max(0))/2
    result=np.eye(4);result[:3,:3]=rotation*scale
    result[:3,3]=np.asarray(settings['center_asset'])-center*scale
    return result.tolist()


def resolve_sources(config, base, output, plan=False):
    validate_contract(config)
    config=copy.deepcopy(config)
    config['visual_mode']=appearance_mode(config)
    if config.get('appearance_pipeline','multiview')=='legacy_mesh':
        return config,[]
    whole=appearance_mode(config)=='whole'
    entries=[config] if whole else config['parts']
    evidence=[]
    for entry in entries:
        spec=entry['multiview']; cfg=(base/spec['config']).resolve()
        upstream,views=check_plan(cfg)
        if spec['seed'] not in upstream.get('seeds',[42]):raise ValueError('Selected seed is not configured.')
        candidates=[views[0]]+sorted(views[1:],key=lambda v:-v['quality'])[:int(upstream.get('anchor_trials',1))-1]
        if spec['anchor'] not in [v['id'] for v in candidates]:raise ValueError('Selected anchor is not configured for generation.')
        name='whole' if whole else entry['name']
        folder=output.parent/(output.name+'-sam3d')/name
        if plan:
            evidence.append(dict(part=name,config=str(cfg),view_count=len(views),anchor=spec['anchor'],output=str(folder)))
            continue
        reused=folder.exists()
        if not reused:
            folder.parent.mkdir(parents=True,exist_ok=True)
            log_path=folder.parent/(name+'.log')
            command=[sys.executable,str(ROOT/'scripts/run_sam3d_multiview.py'),str(cfg),'--mode','consensus','--output',str(folder)]
            print(f'Running multiview SAM3D: {name}, {len(views)} views',flush=True)
            with log_path.open('w') as log:
                result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Multiview generation failed (exit {result.returncode}); no mesh fallback. Log: {log_path}\n'+log_path.read_text()[-4000:])
        mesh,report=verify_generation(folder,cfg,spec)
        report.update(part=name,reused_verified_generation=reused)
        evidence.append(report)
        entry['source_mesh' if whole else 'visual_source']=str(mesh)
        alignment=entry.get('source_alignment' if whole else 'visual_alignment')
        if alignment:
            entry['source_to_asset' if whole else 'visual_to_asset']=align_surface(mesh,alignment)
    return config,evidence
