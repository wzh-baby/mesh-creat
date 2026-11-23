"""Exercise exported URDF geometry/inertias in MuJoCo and render articulated views.

MuJoCo uses the exported convex collision components. This is a smoke test of
assembly/contact, not a calibration of real-world physics or an Isaac Sim test.
"""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation


def numbers(values):
    return ' '.join(f'{float(v):.10g}' for v in values)


def origin(element):
    o=element.find('origin')
    return (np.fromstring(o.get('xyz','0 0 0'),sep=' '),np.fromstring(o.get('rpy','0 0 0'),sep=' ')) if o is not None else (np.zeros(3),np.zeros(3))


def quaternion(rpy):
    q=Rotation.from_euler('xyz',rpy).as_quat()
    return numbers([q[3],*q[:3]])


def convert(directory, config):
    urdf=ET.parse(directory/'model.urdf').getroot()
    xml=ET.Element('mujoco',model=config['name'])
    ET.SubElement(xml,'compiler',angle='radian',autolimits='true',inertiafromgeom='false')
    option=ET.SubElement(xml,'option',timestep='.002',gravity='0 0 -9.81',iterations='100')
    ET.SubElement(option,'flag',filterparent='disable')
    vis=ET.SubElement(xml,'visual')
    ET.SubElement(vis,'global',offwidth='720',offheight='640')
    ET.SubElement(vis,'headlight',ambient='.5 .5 .5',diffuse='.6 .6 .6')
    asset=ET.SubElement(xml,'asset')
    ET.SubElement(asset,'texture',type='skybox',builtin='gradient',rgb1='.93 .95 .98',rgb2='.88 .90 .94',width='256',height='1536')
    world=ET.SubElement(xml,'worldbody')
    ET.SubElement(world,'geom',name='ground',type='plane',size='2 2 .02',rgba='.88 .89 .91 1',friction='.5 .005 .0001')
    ET.SubElement(world,'light',pos='-.5 -1 2',diffuse='.6 .6 .6')
    links={l.get('name'):l for l in urdf.findall('link')}
    joints=urdf.findall('joint')
    props={p['name']:p for p in config['parts']}
    for element in urdf.iter():
        if element.tag in ('mesh','texture'):
            target=directory/element.get('filename')
            if not target.is_file():raise ValueError(f'Broken relative asset reference: {target}')
    def add(name, parent, joint=None):
        link=links[name]
        xyz,rpy=origin(joint) if joint is not None else (np.array([0.,0,.15 if config['base_mode']=='floating' else .005]),np.zeros(3))
        body=ET.SubElement(parent,'body',name=name,pos=numbers(xyz),quat=quaternion(rpy))
        if joint is None and config['base_mode']=='floating':ET.SubElement(body,'freejoint',name='root_free')
        if joint is not None and joint.get('type')!='fixed':
            kind=joint.get('type'); lim=joint.find('limit');dyn=joint.find('dynamics')
            ET.SubElement(body,'joint',name=joint.get('name'),type='hinge' if kind=='revolute' else 'slide',
                          axis=joint.find('axis').get('xyz'),range=f"{lim.get('lower')} {lim.get('upper')}",
                          damping=dyn.get('damping','0'),frictionloss=dyn.get('friction','0'))
        inertial=link.find('inertial'); xyz,rpy=origin(inertial); it=inertial.find('inertia')
        I=np.array([[float(it.get(k)) for k in row] for row in [('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz')]])
        R=Rotation.from_euler('xyz',rpy).as_matrix();I=R@I@R.T
        ET.SubElement(body,'inertial',pos=numbers(xyz),mass=inertial.find('mass').get('value'),fullinertia=numbers([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]))
        for kind in ('visual','collision'):
            for index,item in enumerate(link.findall(kind)):
                material=item.find('material'); texture=material.find('texture') if material is not None else None
                color=material.find('color') if material is not None else None
                if kind=='visual' and color is not None and float(color.get('rgba').split()[-1])==0:continue
                mesh=item.find('geometry/mesh')
                if mesh is None:raise ValueError('Expected compiled mesh geometry')
                ident=f'{name}_{kind}_{index}'
                ET.SubElement(asset,'mesh',name=ident,file=mesh.get('filename'),scale=mesh.get('scale','1 1 1'))
                xyz,rpy=origin(item)
                kw=dict(name=ident,type='mesh',mesh=ident,pos=numbers(xyz),quat=quaternion(rpy))
                if kind=='visual':
                    kw.update(contype='0',conaffinity='0',group='1')
                    if texture is not None:
                        ET.SubElement(asset,'texture',name=ident,type='2d',file=texture.get('filename'))
                        ET.SubElement(asset,'material',name=ident,texture=ident,specular='.1',shininess='.1')
                        kw['material']=ident
                else:
                    kw.update(group='3',rgba='0 0 0 0',friction=numbers([props[name]['dynamic_friction'],.005,.0001]))
                ET.SubElement(body,'geom',**kw)
        for j in joints:
            if j.find('parent').get('link')==name:add(j.find('child').get('link'),body,j)
    add(config['root'],world)
    ET.indent(xml)
    path=directory/'verification_scene.xml';ET.ElementTree(xml).write(path,encoding='unicode')
    return path


def visual_audit(directory, config):
    import trimesh
    from scipy.spatial import cKDTree

    surfaces, details = [], []
    for part in config['parts']:
        mesh = trimesh.load_scene(directory/part['visual'], process=False).to_mesh()
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        counts = np.bincount(mesh.edges_unique_inverse)
        details.append(dict(part=part['name'], faces=len(mesh.faces), watertight=bool(mesh.is_watertight),
                            boundary_edges=int(np.sum(counts==1)), nonmanifold_edges=int(np.sum(counts>2))))
        mesh.apply_transform(np.asarray(part['rest_transform']))
        surfaces.append(mesh)
    assembled = trimesh.util.concatenate(surfaces)
    reference = trimesh.load_scene(directory/'sam3d_surface.glb',process=False).to_mesh()
    # Simplification may leave orphan vertices. They are not part of any surface;
    # OBJ submesh export removes them, so compare only face-referenced geometry.
    orphan_count = len(reference.vertices)-len(np.unique(reference.faces))
    assembled.remove_unreferenced_vertices()
    reference.remove_unreferenced_vertices()
    error = max(cKDTree(assembled.vertices).query(reference.vertices)[0].max(),
                cKDTree(reference.vertices).query(assembled.vertices)[0].max())
    face_error = max(cKDTree(assembled.triangles_center).query(reference.triangles_center)[0].max(),
                     cKDTree(reference.triangles_center).query(assembled.triangles_center)[0].max())
    complete = len(assembled.faces)==len(reference.faces) and max(error,face_error)<1e-6
    warnings = list(config.get('visual_warnings', []))
    if len(config['parts'])>1 and any(p['boundary_edges'] for p in details):
        warnings.append('Open visual part boundaries: interiors/seams have not been reconstructed; physical colliders are separate closed proxies.')
    report = dict(closed_pose_surface_preserved=bool(complete), max_vertex_error_m=float(error),
                  part_topology=details, unreferenced_source_vertices=orphan_count, max_triangle_center_error_m=float(face_error),
                  quality_status='failed' if not complete else 'needs_review' if warnings else 'source_preserved',
                  warnings=warnings, appearance_accuracy_against_images='not measured by this assembly check')
    (directory/'visual_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    if not complete:
        raise ValueError('Exported parts do not preserve the assembled SAM3D surface')
    return report


def verify(directory):
    config=json.loads((directory/'asset.json').read_text())
    appearance=visual_audit(directory,config)
    path=convert(directory,config)
    model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model)
    errors=[]; report=dict(engine='MuJoCo '+mujoco.__version__,source='exported URDF, mesh, texture and convex colliders',inferred_physics=True)
    moving=[j for j in config['joints'] if j['type']!='fixed']
    if moving:
        minimum=0.;states=[]
        for j in moving:
            jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,j['name']); qadr=model.jnt_qposadr[jid]
            for value in np.linspace(j['lower'],j['upper'],25):
                data.qpos[qadr]=value;mujoco.mj_forward(model,data)
                for contact in data.contact:
                    if model.geom_bodyid[contact.geom1] and model.geom_bodyid[contact.geom2]:minimum=min(minimum,float(contact.dist))
            mujoco.mj_resetData(model,data)
            start=data.qpos[qadr];dof=model.jnt_dofadr[jid]
            for _ in range(1500):
                data.qfrc_applied[dof]=min(j['effort'], max(j['friction']*2,1.5));mujoco.mj_step(model,data)
            opened=float(data.qpos[qadr])
            for _ in range(1500):
                data.qfrc_applied[dof]=-min(j['effort'], max(j['friction']*2,1.5));mujoco.mj_step(model,data)
            closed=float(data.qpos[qadr])
            states.append(dict(joint=j['name'],start=float(start),opened=opened,closed=closed,range=[j['lower'],j['upper']]))
            tolerance=max(2e-4,.02*(j['upper']-j['lower']))
            if opened < j['lower']+.3*(j['upper']-j['lower']) or abs(closed-j['lower'])>tolerance or opened>j['upper']+tolerance:errors.append('joint did not open/close within limits under applied effort')
        report.update(joint_motion=states,swept_interlink_penetration_m=-minimum)
        if minimum < -.001:errors.append('interlink collision penetration exceeds 1 mm')
    else:
        for _ in range(2000):mujoco.mj_step(model,data)
        speed=float(np.max(np.abs(data.qvel),initial=0));rootid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,config['root'])
        height=float(data.xpos[rootid,2]);report.update(simulation_seconds=float(data.time),final_speed=speed,root_height_m=height,contact_count=data.ncon)
        if config['base_mode']=='floating' and (data.ncon==0 or height < -.05 or speed>.1):errors.append('rigid did not settle on ground')
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():errors.append('nonfinite simulation state')
    report['errors']=errors;report['passed']=not errors
    (directory/'simulation_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    (directory/'validation.json').write_text(json.dumps(dict(physics_passed=not errors, visual_quality=appearance['quality_status'],
        production_ready=False, reason='Physical parameters are priors; validate against observations before production use.'),indent=2)+'\n')
    renderer=mujoco.Renderer(model,height=640,width=720)
    opt=mujoco.MjvOption();opt.geomgroup[3]=0
    frames=[]
    import trimesh
    extent_mesh=trimesh.load_scene(directory/'sam3d_surface.glb').to_mesh()
    for i in range(3):
        mujoco.mj_resetData(model,data)
        cam=mujoco.MjvCamera();cam.elevation=-20
        if moving:
            j=moving[0];jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,j['name'])
            data.qpos[model.jnt_qposadr[jid]]=j['lower']+(j['upper']-j['lower'])*i/2
            cam.lookat[:]=[0,-.07,.24];cam.distance=1.25;cam.azimuth=120
            label=f"Cabinet | {np.rad2deg(data.qpos[model.jnt_qposadr[jid]]):.0f} degrees"
        else:
            # Fixed-base scenes have no free-joint qpos. Keep the legacy
            # floating-root placement only when a free joint is present.
            if data.qpos.size >= 3:
                data.qpos[2]=.005
            cam.lookat[:]=extent_mesh.bounds.mean(axis=0)+[0,0,.005]
            cam.distance=float(max(extent_mesh.extents)*3.1);cam.azimuth=[90,0,135][i];cam.elevation=[-15,-15,-25][i]
            label=config['name']+' | '+['front','side','oblique'][i]
        mujoco.mj_forward(model,data);renderer.update_scene(data,camera=cam,scene_option=opt)
        im=Image.fromarray(renderer.render().copy());ImageDraw.Draw(im).text((16,16),label,fill='black');frames.append(im)
    renderer.close()
    strip=Image.new('RGB',(2160,640),'white')
    for i,im in enumerate(frames):strip.paste(im,(i*720,0))
    strip.save(directory/'preview.png')
    print(json.dumps(report,indent=2))
    if errors:raise ValueError(errors)

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('directory',type=Path);a=p.parse_args();verify(a.directory.resolve())
