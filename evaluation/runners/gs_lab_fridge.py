"""Author a scanned refrigerator partition and its two-door USD articulation.

Proven on the LAB capture (lab_home_fridge_001); the eai capture (eai_room_fridge_001) uses the same
route with its authored capture-to-scene transform and a room collision without the fridge's boxes.

Prototype only: the original capture stays read-only. Unseen interior geometry,
inertia, collision and hinge locations are authored approximations. No robot
commands or hand routines are run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, asset_metadata

sys.path.insert(0, str(Path(__file__).parent))
from gs_gaussian_partition import (
    PARTICLE_ATTRIBUTES, read_field, source_to_local_matrix, write_residual, write_subset,
)
from gs_walk_scene_setup import field_transform


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_config(scene_id):
    index = json.loads((REPO_ROOT/'configs/index.json').read_text())
    return json.loads((REPO_ROOT/'configs'/index['scenes'][scene_id]).read_text())


def fridge_instance(config):
    """The fixed object this builder authors: `fridge_authoring.built_asset_id` when set (the scene's first fixed object
    may have moved on to another fridge asset; a historical record is not an asset reference for distribution), else
    the scene's first fixed object."""
    instance = config['fixed_objects'][0]
    asset_id = config['fridge_authoring'].get('built_asset_id')
    return dict(instance, asset_id=asset_id) if asset_id else instance


def material(stage, path, color, roughness, opacity=1.):
    result = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    if opacity < 1.:
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
    result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return result


def glass(stage, path, spec):
    """Physical glass/clear plastic (OVRTX OmniGlass MDL) with a translucent preview fallback."""
    result = material(stage, path, spec['color'], spec.get('frosting_roughness', 0.), .3)
    mdl = UsdShade.Shader.Define(stage, path+'/mdl')
    mdl.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'), 'mdl')
    mdl.SetSourceAssetSubIdentifier('OmniGlass', 'mdl')
    mdl.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec['color']))
    mdl.CreateInput('glass_ior', Sdf.ValueTypeNames.Float).Set(spec['ior'])
    mdl.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(spec.get('frosting_roughness', 0.))
    mdl.CreateInput('depth', Sdf.ValueTypeNames.Float).Set(spec.get('absorption_depth_m', .001))
    mdl.CreateInput('thin_walled', Sdf.ValueTypeNames.Bool).Set(spec.get('thin_walled', False))
    result.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
    return result


def box(stage, path, center, size, surface, *, visible=True, collide=True):
    """One analytic box shared by visible interior geometry and native collision."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if visible:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(surface)
        if surface.GetPrim().GetChild('mdl'):
            # RTPT shadow rays treat refractive geometry as opaque unless this primvar is set: glass shelves then
            # shadow everything below them and render black.
            cube.GetPrim().CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
    else:
        cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return cube


def body(stage, path, offset, mass, center_of_mass, inertia):
    result = UsdGeom.Xform.Define(stage, path)
    result.AddTranslateOp().Set(Gf.Vec3d(*offset))
    UsdPhysics.RigidBodyAPI.Apply(result.GetPrim())
    api = UsdPhysics.MassAPI.Apply(result.GetPrim())
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center_of_mass))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    return result


def author_fridge(config, subsets, asset_path, textures=None):
    settings = config['fridge_authoring']
    instance = fridge_instance(config)
    position = np.asarray(instance['position_m'])
    rotation = Rotation.from_euler('xyz', instance['rotation_deg'], degrees=True).as_matrix()
    stage = Usd.Stage.CreateNew(str(asset_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/refrigerator')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    cream = material(stage, '/refrigerator/materials/interior', settings.get('interior_color', [.66,.65,.61]),
                     settings.get('interior_roughness', .46))
    rubber = material(stage, '/refrigerator/materials/gasket', [.035,.035,.033], .7)
    glass_specs = settings.get('glass', {})
    shelf = (glass(stage, '/refrigerator/materials/shelf_glass', glass_specs['shelf']) if 'shelf' in glass_specs else
             material(stage, '/refrigerator/materials/shelf', [.58,.60,.57], .24, settings.get('shelf_opacity', 1.)))
    clear_plastic = glass(stage, '/refrigerator/materials/clear_plastic', glass_specs['plastic']) if 'plastic' in glass_specs else cream
    cabinet_path = '/refrigerator/cabinet'
    width, depth, height = (settings[k] for k in ('width','depth','height'))
    thickness = settings['interior_wall_thickness']
    split = settings['door_split_height']
    body(stage, cabinet_path, [0,0,0], settings['cabinet_mass_kg_estimate'],
        [-depth/2,0,height/2], [7.8,8.5,2.])
    # A hollow box, never a solid collision hull around the available storage volume.
    pieces = [
        ('back', [-depth+thickness/2,0,height/2], [thickness,width,height]),
        ('left', [-depth/2,-width/2+thickness/2,height/2], [depth,thickness,height]),
        ('right', [-depth/2,width/2-thickness/2,height/2], [depth,thickness,height]),
        ('bottom', [-depth/2,0,thickness/2], [depth,width,thickness]),
        ('top', [-depth/2,0,height-thickness/2], [depth,width,thickness]),
        ('divider', [-depth/2,0,split], [depth,width,thickness]),
    ]
    # Leave a small recess at the cabinet mouth so closed doors do not intersect walls.
    # Optional dark outer shell: the scanned cabinet sides are sparse, so a cream wall would show
    # through them; a thin cream liner keeps the opened interior light.
    shell = (material(stage, '/refrigerator/materials/shell', settings['cabinet_shell_color'], .5)
             if settings.get('cabinet_shell_color') else None)
    inward = {'back':(1,0),'left':(1,1),'right':(-1,1),'top':(-1,2)}
    for name, center, size in pieces:
        if name in ('left','right','bottom','top','divider'):
            center[0] -= .055; size[0] -= .11
        if shell and name in ('bottom','divider'):
            size[1] = width-2*thickness  # keep cream edges inside the dark side walls
        box(stage, cabinet_path+'/'+name, center, size, shell if shell and name in inward else cream)
        if shell and name in inward:
            sign, axis = inward[name]
            liner_center, liner_size = list(center), list(size)
            liner_center[axis] += sign*(size[axis]/2+.0015); liner_size[axis] = .003
            box(stage, cabinet_path+'/'+name+'_liner', liner_center, liner_size, cream, collide=False)
    shelf_front = settings.get('shelf_front_x', -.095)  # LAB: shelves reach 9.5 cm behind the door front
    shelf_back = -depth+thickness
    for i, z in enumerate(settings['shelves_z']):
        box(stage, cabinet_path+f'/shelf_{i}', [(shelf_front+shelf_back)/2,0,z],
            [shelf_front-shelf_back,width-2*thickness,settings['shelf_thickness']], shelf)
    trim = settings.get('shelf_trim', {})
    for i in trim.get('shelves', []):
        # Opaque front edge in the liner white (visual only): 1 mm proud of the shelf's front, top and
        # bottom faces so no faces coincide; the glass edge alone renders as a dark line.
        d = trim['depth_m']
        box(stage, cabinet_path+f'/shelf_{i}_trim', [shelf_front-d/2+.0005,0,settings['shelves_z'][i]],
            [d+.001,width-2*thickness,settings['shelf_thickness']+.002], cream, collide=False)
    if settings.get('crisper'):
        # Transparent crisper drawer below the lowest shelf (visual; its floor is the cabinet bottom).
        crisper = settings['crisper']
        (x0, x1), (z0, z1) = crisper['x'], crisper['z']
        # Clear crisper drawer front and its glass cover shelf.
        box(stage, cabinet_path+'/crisper_front', [x1-.003,0,(z0+z1)/2], [.006,width-2*thickness-.01,z1-z0], clear_plastic, collide=False)
        box(stage, cabinet_path+'/crisper_top', [(x0+x1)/2,0,z1], [x1-x0,width-2*thickness-.01,.004], shelf, collide=False)
    offsets = {'cabinet': [0.,0.,0.]}
    door_report = []
    for i, (name, bottom, top) in enumerate([
        ('upper_door', split+.018, height-.012),
        ('lower_door', .045, split-.018),
    ]):
        hinge = [settings['door_hinge_x'], settings['door_hinge_y'], (bottom+top)/2]
        offsets[name] = hinge
        door_path = '/refrigerator/'+name
        door_height = top-bottom
        mass = settings['door_mass_kg_estimates'][i]
        body(stage, door_path, hinge, mass, [-.033,-width/2,0],
            [mass*(width**2+door_height**2)/12, mass*door_height**2/12,
             mass*width**2/12])
        # This is the unseen door liner. The captured silver front remains Gaussian.
        box(stage, door_path+'/liner', [-.047,-width/2,0], [.018,width-.012,door_height], cream)
        if settings.get('door_edge_color'):
            # Silver door edges, seen once the door opens (the scan sees only the front).
            edge_material = material(stage, '/refrigerator/materials/door_edge', settings['door_edge_color'], .35)
            # Recessed 1.2 cm behind the captured front so they never outline the closed door.
            for edge, center, size in [
                ('edge_free',[-.026,-width+.002,0],[.028,.004,door_height]),
                ('edge_hinge',[-.026,-.002,0],[.028,.004,door_height]),
                ('edge_bottom',[-.026,-width/2,-door_height/2+.002],[.028,width,.004]),
                ('edge_top',[-.026,-width/2,door_height/2-.002],[.028,width,.004]),
            ]:
                box(stage, door_path+'/'+edge, center, size, edge_material, collide=False)
        inner = settings.get('door_inner', {}).get(name, {})
        back = -.056  # inner face of the liner, door-body frame
        inset = inner.get('inset_m', .04)
        if inner.get('rim_depth_m'):
            # Moulded rim around the inner door panel (upper door in the reference video).
            r, t = inner['rim_depth_m'], .02
            for edge, center, size in [
                ('rim_free',[back-r/2,-width+.03+t/2,0],[r,t,door_height-.06]),
                ('rim_hinge',[back-r/2,-.03-t/2,0],[r,t,door_height-.06]),
                ('rim_bottom',[back-r/2,-width/2,-door_height/2+.03+t/2],[r,width-.06,t]),
                ('rim_top',[back-r/2,-width/2,door_height/2-.03-t/2],[r,width-.06,t]),
            ]:
                box(stage, door_path+'/'+edge, center, size, cream)
        for b, spec in enumerate(inner.get('bins', [])):
            # Open door bin: floor, inner lip and side walls; collision so items can rest in it.
            z0 = -door_height/2+spec['z_fraction']*door_height
            d, lip, span = spec['depth_m'], spec['lip_m'], width-2*inset
            for part, center, size, *look in [
                ('floor',[back-d/2,-width/2,z0+.003],[d,span,.006]),
                ('lip',[back-d+.003,-width/2,z0+lip/2],[.006,span,lip], clear_plastic),
                ('side_free',[back-d/2,-width+inset+.003,z0+lip/2],[d,.006,lip]),
                ('side_hinge',[back-d/2,-inset-.003,z0+lip/2],[d,.006,lip]),
            ]:
                box(stage, door_path+f'/bin_{b}_{part}', center, size, look[0] if look else cream)
        box(stage, door_path+'/door_collision', [-.017,-width/2,0], [.042,width-.012,door_height],
            cream, visible=False)
        for edge, center, size in [
            ('left',[-.061,-width+.012,0],[.008,.014,door_height-.015]),
            ('right',[-.061,-.012,0],[.008,.014,door_height-.015]),
            ('bottom',[-.061,-width/2,-door_height/2+.011],[.008,width-.02,.014]),
            ('top',[-.061,-width/2,door_height/2-.011],[.008,width-.02,.014]),
        ]:
            box(stage, door_path+'/gasket_'+edge,center,size,rubber)
        joint = UsdPhysics.RevoluteJoint.Define(stage, '/refrigerator/'+name.replace('door','hinge'))
        joint.CreateBody0Rel().SetTargets([cabinet_path])
        joint.CreateBody1Rel().SetTargets([door_path])
        joint.CreateAxisAttr('Z')
        joint.CreateLocalPos0Attr(Gf.Vec3f(*hinge))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLowerLimitAttr(0.)
        joint.CreateUpperLimitAttr(settings['door_max_angle_deg'])
        joint.CreateCollisionEnabledAttr(True)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
        drive.CreateStiffnessAttr(0.)
        drive.CreateDampingAttr(.08)
        door_report.append({'name':name,'hinge_local_m':hinge,'mass_kg_estimate':mass,
                            'limits_deg':[0,settings['door_max_angle_deg']]})
    # CAD door handles ride on their door body; their collision pieces become door colliders.
    for handle in settings.get('door_handles', []):
        part = UsdGeom.Xform.Define(stage, '/refrigerator/'+handle['door']+'/'+handle['name'])
        part.GetPrim().GetReferences().AddReference(
            os.path.relpath(REPO_ROOT/handle['usd'], asset_path.parent))
        part.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(handle['fridge_local_translation_m'])
                                              -np.asarray(offsets[handle['door']]))))
        part.AddRotateXYZOp().Set(Gf.Vec3f(*handle['rotation_deg']))
        door_report.append({'handle':handle['name'],'door':handle['door'],
                            'fridge_local_translation_m':handle['fridge_local_translation_m']})
    for name, baked in (textures or {}).items():
        # Baked straight-on door front: emissive (pre-lit like the splats), on the door's front plane.
        bottom, top = baked['bottom_m'], baked['top_m']
        x = -offsets[name][0]  # fridge-local front plane x = 0
        z0, z1 = bottom-offsets[name][2], top-offsets[name][2]
        y0, y1 = -width/2-offsets[name][1], width/2-offsets[name][1]
        quad = UsdGeom.Mesh.Define(stage, '/refrigerator/'+name+'/front_texture')
        quad.CreatePointsAttr([Gf.Vec3f(x,y0,z0),Gf.Vec3f(x,y1,z0),Gf.Vec3f(x,y1,z1),Gf.Vec3f(x,y0,z1)])
        quad.CreateFaceVertexCountsAttr([4]); quad.CreateFaceVertexIndicesAttr([0,1,2,3])
        quad.CreateNormalsAttr([Gf.Vec3f(1,0,0)]*4); quad.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        st = UsdGeom.PrimvarsAPI(quad).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(0,0),Gf.Vec2f(1,0),Gf.Vec2f(1,1),Gf.Vec2f(0,1)])
        look = UsdShade.Material.Define(stage, '/refrigerator/materials/'+name+'_front')
        surface = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('surface')); surface.CreateIdAttr('UsdPreviewSurface')
        reader = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('st')); reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        image = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('texture')); image.CreateIdAttr('UsdUVTexture')
        image.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.relpath(REPO_ROOT/baked['texture'], asset_path.parent))
        image.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(settings['door_front_texture'].get('color_space','raw'))
        image.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        k = settings['door_front_texture'].get('emissive_scale', 1.)  # matches the splats' rendered brightness
        image.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(k,k,k,1))
        rgb = image.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0,0,0))
        surface.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
        look.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(look)
    for name, subset_path in subsets.items():
        if textures and name in textures:
            continue  # the baked front replaces this door's splats
        visual = UsdGeom.Xform.Define(stage, '/refrigerator/'+name+'/captured_visual')
        visual.GetPrim().GetReferences().AddReference(os.path.relpath(subset_path, asset_path.parent))
        visual.AddTransformOp().Set(source_to_local_matrix(position, rotation, offsets[name]))
    stage.GetRootLayer().Save()
    return door_report


def door_extents(settings):
    split, height = settings['door_split_height'], settings['height']
    return {'upper_door': (split+.018, height-.012), 'lower_door': (.045, split-.018)}


def bake_door_fronts(field, selected, local, capture, rotation, settings, bundle):
    """Orthographic front view of each door's splats, alpha-composited front to back, as a texture.

    A reflective door is reconstructed as a translucent front over splats at reflection depth; those only
    look right where the scan put them. Baking the straight-on view onto a flat door front lets the door
    keep its real thickness and interior. The texture stores the splats' own radiance (pre-lit, raw).
    """
    from PIL import Image
    spec = settings['door_front_texture']
    texel, depth = spec['texel_m'], settings['door_backing_depth_m']
    half = settings['width']/2
    region = selected & (local[:,0]>=settings['door_front_min_x']-depth)
    opacity = np.asarray(field.GetAttribute('opacities').Get())
    colour = np.clip(.5+.28209479*np.asarray(field.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get())
                     .reshape(len(opacity),-1,3)[:,0],0,1)
    axes = rotation.T@capture[:3,:3]@Rotation.from_quat(np.asarray(field.GetAttribute('orientations').Get())).as_matrix()
    scales = np.asarray(field.GetAttribute('scales').Get()).astype(np.float64)
    result = {}
    for name, (bottom, top) in door_extents(settings).items():
        idx = np.flatnonzero(region & (local[:,2]>bottom-.03) & (local[:,2]<top+.03))
        idx = idx[np.argsort(-local[idx,0])]  # nearest to a viewer in front of the door first
        nu, nv = int(round(2*half/texel)), int(round((top-bottom)/texel))
        acc, trans = np.zeros((nv,nu,3)), np.ones((nv,nu))
        for i in idx:
            a = axes[i]; cov = (a*scales[i]**2)@a.T
            c2 = cov[1:3,1:3]  # orthographic projection along the door normal keeps the y-z block
            inv = np.linalg.inv(c2+np.eye(2)*1e-8)
            r = 3*np.sqrt(np.diag(c2))
            u0, u1 = int((local[i,1]-r[0]+half)/texel), int((local[i,1]+r[0]+half)/texel)+1
            v0, v1 = int((top-local[i,2]-r[1])/texel), int((top-local[i,2]+r[1])/texel)+1
            u0, v0, u1, v1 = max(u0,0), max(v0,0), min(u1,nu), min(v1,nv)
            if u0>=u1 or v0>=v1:
                continue
            uu = (np.arange(u0,u1)+.5)*texel-half-local[i,1]
            vv = top-(np.arange(v0,v1)+.5)*texel-local[i,2]
            dy, dz = np.meshgrid(uu, vv)
            q = inv[0,0]*dy*dy+2*inv[0,1]*dy*dz+inv[1,1]*dz*dz
            alpha = np.minimum(.99, opacity[i]*np.exp(-.5*q))
            t = trans[v0:v1,u0:u1]
            acc[v0:v1,u0:u1] += (t*alpha)[...,None]*colour[i]
            trans[v0:v1,u0:u1] = t*(1-alpha)
        covered = 1-trans
        fill = np.median(acc[covered>.5]/covered[covered>.5,None], axis=0)
        image = acc+trans[...,None]*fill  # rare uncovered texels take the door's median colour
        path = bundle/f'{name}_front.png'
        Image.fromarray((np.clip(image,0,1)*255+.5).astype(np.uint8)).save(path)
        result[name] = {'texture':str(path.relative_to(REPO_ROOT)),'pixels':[nu,nv],'texel_m':texel,
                        'splats':int(len(idx)),'uncovered_fraction':float((covered<.5).mean()),
                        'bottom_m':bottom,'top_m':top}
    return result


def write_room_collision(config):
    """Copy the room's static collision without the boxes inside the fridge footprint.

    The fridge brings its own cabinet and door collision; a scan box left in its place would
    block the doors and the storage volume.
    """
    settings = config['fridge_authoring']
    spec = settings['room_collision']
    instance = fridge_instance(config)
    rotation = Rotation.from_euler('xyz', instance['rotation_deg'], degrees=True).as_matrix()
    source = Usd.Stage.Open(str(asset_file(spec['source_asset'], spec['source_field'])))
    target = REPO_ROOT/asset_metadata(config['background_asset'])['files'][config['collision_field']]
    if target.exists():
        raise FileExistsError(target)
    stage = Usd.Stage.CreateNew(str(target))
    stage.GetRootLayer().TransferContent(source.GetRootLayer())
    low, high = np.asarray(settings['bounds_local_source_units'])
    margin = spec['footprint_margin_m']
    removed = []
    for prim in list(stage.Traverse()):
        if prim.GetTypeName() != 'Cube' or not prim.GetName().startswith('obstacle_'):
            continue
        centre = np.asarray(prim.GetAttribute('xformOp:translate').Get())
        half = np.asarray(prim.GetAttribute('xformOp:scale').Get())/2
        corners = centre+np.array([[sx,sy,0] for sx in (-1,1) for sy in (-1,1)])*half
        local = (corners-np.asarray(instance['position_m']))@rotation
        overlap = (local[:,:2].max(0)>low[:2]-margin).all() and (local[:,:2].min(0)<high[:2]+margin).all()
        if overlap:
            removed.append(prim.GetName())
    for name in removed:
        stage.RemovePrim(stage.GetDefaultPrim().GetPath().AppendPath('obstacles/'+name))
    stage.GetRootLayer().Save()
    return removed


# Settings that shape the Gaussian partition, the door-front bakes and the room collision. `--author-only` reuses
# those outputs, so it refuses to run when any of them differs from the last full build.
PARTITION_SETTINGS = ('source_asset', 'source_field', 'expected_source_sha256', 'bundle_dir', 'bounds_local_source_units',
                      'door_front_min_x', 'door_liner_clearance_sigma', 'door_backing_depth_m', 'door_backing_edge_margin_m',
                      'door_split_height', 'width', 'depth', 'height', 'interior_wall_thickness', 'door_front_texture',
                      'room_collision')


def reauthor(config):
    """Re-author only the articulation USD from the last full build's subsets and door-front textures.

    The room visual and collision layers stay untouched, including the layers later builders (cabinets, glass
    doors) stacked on them; a full build would overwrite them.
    """
    settings, instance = config['fridge_authoring'], fridge_instance(config)
    files = asset_metadata(instance['asset_id'])['files']
    report_path = REPO_ROOT/files['build_report']
    report = json.loads(report_path.read_text())
    changed = [k for k in PARTITION_SETTINGS if settings.get(k) != report['authoring_config'].get(k)]
    if changed or instance != report['source_pose']:
        raise ValueError(f'Partition inputs changed since the last full build ({changed or "pose"}); run the full build')
    bundle = REPO_ROOT/settings.get('bundle_dir','assets/bundles/user/lab_home_fridge_001')
    subsets = {name:bundle/(name+'.usdc') for name in ('cabinet','upper_door','lower_door')}
    missing = [str(path) for path in subsets.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f'Partition subsets of the last full build are missing: {missing}')
    report['door_proxies'] = author_fridge(config,subsets,REPO_ROOT/files['newton_usd'],report['door_front_textures'])
    report['authoring_config'] = settings
    report_path.write_text(json.dumps(report,indent=2)+'\n')


def build(config, output):
    settings = config['fridge_authoring']
    source_path = asset_file(settings['source_asset'], settings['source_field'])
    before_hash = file_hash(source_path)
    if before_hash != settings['expected_source_sha256']:
        raise ValueError('Capture checksum differs from authoring configuration')
    source, field = read_field(source_path)
    if int(field.GetAttribute('radiance:sphericalHarmonicsDegree').Get()) != 0:
        raise ValueError('Only SH0 captures have been inspected for this partition')
    # Selection works in the scene frame; the subsets keep the field's own capture transform.
    capture = field_transform(field)
    positions = np.asarray(field.GetAttribute('positions').Get())
    instance = fridge_instance(config)
    rotation = Rotation.from_euler('xyz', instance['rotation_deg'], degrees=True).as_matrix()
    local = (positions@capture[:3,:3].T+capture[:3,3]-np.asarray(instance['position_m']))@rotation
    low, high = np.asarray(settings['bounds_local_source_units'])
    selected = np.all((local>=low)&(local<=high),axis=1)
    door = selected & (local[:,0]>=settings['door_front_min_x'])
    backing_depth = settings.get('door_backing_depth_m')
    if backing_depth:
        # Gaussian surfaces are layered: a translucent front over opaque splats a few cm behind it.
        # Those backing splats belong to the door, otherwise the closed door looks stained.
        margin = settings.get('door_backing_edge_margin_m', 0.)
        split = settings['door_split_height']
        # Only backing inside the door-bin walls; edge splats would streak across them once open.
        inside_edges = ((np.abs(local[:,1])<settings['width']/2-margin)
                        & (np.abs(local[:,2]-split)>margin) & (local[:,2]>.045+margin)
                        & (local[:,2]<settings['height']-.012-margin))
        door |= selected & (local[:,0]>=settings['door_front_min_x']-backing_depth) & inside_edges
    # Dark floaters inside the unseen storage volume would appear in front of
    # the authored liner once a door opens; they stay masked in the residual.
    width, depth, height, wall = (settings[k] for k in ('width','depth','height','interior_wall_thickness'))
    interior = (selected & ~door & (np.abs(local[:,1])<width/2-wall) & (local[:,0]>-depth+wall)
                & (local[:,2]>wall) & (local[:,2]<height-wall))
    # Door splats whose extent along the door normal crosses the liner front
    # show through it as dark streaks when the door is open; hide them as well.
    axes = Rotation.from_quat(np.asarray(field.GetAttribute('orientations').Get())).as_matrix()
    normal = capture[:3,:3].T@rotation[:,0]  # door normal in the capture frame of the splat axes
    sigma = np.linalg.norm(np.einsum('nij,i->nj',axes,normal)*np.asarray(field.GetAttribute('scales').Get()),axis=1)
    through_liner = door & (local[:,0]-settings['door_liner_clearance_sigma']*sigma<settings['door_front_min_x'])
    if backing_depth:
        through_liner[:] = False  # the liner is moved behind the backing instead
    door &= ~through_liner
    interior |= through_liner
    masks = {'cabinet':selected&~door&~interior,
             'upper_door':door&(local[:,2]>=settings['door_split_height']),
             'lower_door':door&(local[:,2]<settings['door_split_height'])}
    bundle = REPO_ROOT/settings.get('bundle_dir','assets/bundles/user/lab_home_fridge_001')
    bundle.mkdir(parents=True,exist_ok=True)
    subsets = {name:bundle/(name+'.usdc') for name in masks}
    for name in masks:
        write_subset(source,field,np.flatnonzero(masks[name]),subsets[name])
    textures = bake_door_fronts(field,selected,local,capture,rotation,settings,bundle) if settings.get('door_front_texture') else None
    residual = REPO_ROOT/asset_metadata(config['background_asset'])['files']['visual_usd']
    write_residual(source,field,selected,residual)
    asset_meta = asset_metadata(instance['asset_id'])
    asset_path = REPO_ROOT/asset_meta['files']['newton_usd']
    doors = author_fridge(config,subsets,asset_path,textures)
    removed_boxes = write_room_collision(config) if settings.get('room_collision') else None
    # A scene-independent native capture partition check, before rendering or physics.
    checks = {}
    for name, path in subsets.items():
        _, subset = read_field(path)
        checks[name] = {attr:bool(np.array_equal(
            np.asarray(subset.GetAttribute(attr).Get()),
            np.asarray(field.GetAttribute(attr).Get())[masks[name]]))
            for attr in PARTICLE_ATTRIBUTES}
    _, remainder = read_field(residual)
    opacity = np.asarray(remainder.GetAttribute('opacities').Get())
    checks['residual'] = {'selected_opacity_zero':bool(np.all(opacity[selected]==0)),
        'other_opacity_exact':bool(np.array_equal(opacity[~selected],
            np.asarray(field.GetAttribute('opacities').Get())[~selected])),
        **{a:bool(np.array_equal(np.asarray(remainder.GetAttribute(a).Get()),
            np.asarray(field.GetAttribute(a).Get()))) for a in PARTICLE_ATTRIBUTES if a!='opacities'}}
    if not all(all(result.values()) for result in checks.values()):
        raise RuntimeError('Gaussian partition invariance failed')
    report = {'source_sha256_before':before_hash,'source_sha256_after':file_hash(source_path),
        'source_splats':len(positions),'selected_splats':int(selected.sum()),
        'component_splats':{name:int(mask.sum()) for name,mask in masks.items()},
        'hidden_splats':{'interior_floaters':int((interior&~through_liner).sum()),'door_through_liner':int(through_liner.sum())},
        'residual_active_splats':int((~selected).sum()),'attribute_checks':checks,
        'partition_policy':'Exact subsets; only residual opacity at selected indices is zeroed',
        'authoring_config':settings,'source_pose':instance,'door_proxies':doors,
        'newton_asset':asset_meta['files']['newton_usd'],'room_collision_boxes_removed':removed_boxes,
        'door_front_textures':textures,
        'limits':config['validation_limits']}
    assert report['source_sha256_before']==report['source_sha256_after']
    (REPO_ROOT/asset_meta['files']['build_report']).write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(output/'selection.npz',**{k:np.flatnonzero(v) for k,v in masks.items()})
    (output/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    # Portable review composition: captured pieces at their original source pose.
    review_path = REPO_ROOT/asset_metadata(config['background_asset'])['files']['usd']
    review = Usd.Stage.CreateNew(str(review_path))
    UsdGeom.SetStageUpAxis(review,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(review,1.)
    world = UsdGeom.Xform.Define(review,'/World');review.SetDefaultPrim(world.GetPrim())
    review.DefinePrim('/World/background').GetReferences().AddReference(os.path.relpath(residual,review_path.parent))
    review.DefinePrim('/World/floor').GetReferences().AddReference(os.path.relpath(
        asset_file(config['background_asset'],config['collision_field']),review_path.parent))
    fridge = UsdGeom.Xform.Define(review,'/World/refrigerator')
    fridge.GetPrim().GetReferences().AddReference(os.path.relpath(asset_path,review_path.parent))
    fridge.AddTranslateOp().Set(Gf.Vec3d(*instance['position_m']))
    fridge.AddRotateXYZOp().Set(Gf.Vec3f(*instance['rotation_deg']))
    review.GetRootLayer().Save()
    print(json.dumps({k:report[k] for k in ('source_splats','selected_splats','component_splats','newton_asset')},indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',required=True)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--author-only',action='store_true',
                        help='re-author the articulation USD from the existing partition; room layers stay untouched')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    config = read_config(args.scene)
    (args.output/'resolved_scene.json').write_text(json.dumps(config,indent=2)+'\n')
    if args.author_only:
        reauthor(config)
    else:
        build(config,args.output)


if __name__=='__main__':
    main()
