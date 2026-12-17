"""Attach Newton-readable rigid USD physics and create plush tetrahedral cores."""
from __future__ import annotations

import json
from pathlib import Path

import gmsh
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

GROUP = Path(__file__).resolve().parent
ROOT = GROUP.parents[3]
SPECS = json.loads((GROUP / 'specs.json').read_text())['products']

SOFT_MODULUS_PA = {21:60000., 22:18000., 23:22000., 24:100000.}


def tetrahedral_core(path, row, mass_kg):
    # Gmsh tetrahedralizes the exact Blender visual boundary. No display or
    # collision proxy is substituted for the deforming toy in the test.
    visual=np.load(path/'physics/visual_surface.npz')
    surface=np.asarray(visual['points_m'],dtype=np.float64)
    faces=np.asarray(visual['faces'],dtype=np.int32)
    if row==22:
        # SANDBI is convex: one centroid fan uses the exact outer triangles
        # and avoids needless Gmsh interior subdivisions of a small ball.
        points=np.vstack([surface,surface.mean(axis=0)])
        tets=np.column_stack([faces,np.full(len(faces),len(surface),dtype=np.int32)])
    else:
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal',0)
            gmsh.option.setNumber('Mesh.CharacteristicLengthMax',.2)
            gmsh.model.add(path.name)
            gmsh.model.addDiscreteEntity(2,1)
            gmsh.model.mesh.addNodes(2,1,list(range(1,len(surface)+1)),surface.ravel().tolist())
            gmsh.model.mesh.addElementsByType(1,2,list(range(1,len(faces)+1)),(faces+1).ravel().tolist())
            gmsh.model.mesh.createTopology()
            loop=gmsh.model.geo.addSurfaceLoop([1])
            gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
            gmsh.model.mesh.generate(3)
            node_ids,coords,_=gmsh.model.mesh.getNodes()
            node_map=dict(zip(map(int,node_ids),coords.reshape(-1,3)))
            assert np.allclose(np.asarray([node_map[i+1] for i in range(len(surface))]),surface,atol=1e-8)
            boundary=gmsh.model.mesh.getElementsByType(2,1)[1].reshape(-1,3)
            assert {tuple(sorted(t)) for t in boundary}=={tuple(sorted(t+1)) for t in faces}
            extra_ids=sorted(set(map(int,node_ids))-set(range(1,len(surface)+1)))
            points=np.vstack([surface,np.asarray([node_map[i] for i in extra_ids]).reshape(-1,3)])
            mapping={i+1:i for i in range(len(surface))}
            mapping.update({node_id:len(surface)+j for j,node_id in enumerate(extra_ids)})
            raw=gmsh.model.mesh.getElementsByType(4)[1].reshape(-1,4)
            tets=np.asarray([[mapping[int(i)] for i in tet] for tet in raw],dtype=np.int32)
        finally:
            gmsh.finalize()
    vol=np.einsum('ij,ij->i',np.cross(points[tets[:,1]]-points[tets[:,0]],
                    points[tets[:,2]]-points[tets[:,0]]),points[tets[:,3]]-points[tets[:,0]])/6
    tets[vol<0,1],tets[vol<0,2]=tets[vol<0,2].copy(),tets[vol<0,1].copy()
    if len(tets)>500 or np.min(np.abs(vol))<1e-12:
        raise RuntimeError(f'{path.name}: {len(tets)} tetrahedra or degenerate cells; refine mesh')
    physics=path/'physics'; physics.mkdir(exist_ok=True)
    np.savez_compressed(physics/'deformable_core.npz',points_m=points.astype('f'),
                        tets=tets,surface_triangles=faces,
                        surface_vertex_count=len(surface),
                        surface_material_ids=np.asarray(visual['material_ids'],dtype=np.int8))
    # An effective bulk approximation for polyester cover and hollow-fibre fill.
    # No measured SKU-specific force-displacement curve is available.
    young_pa=SOFT_MODULUS_PA[row]
    nu=.25
    mu=young_pa/(2*(1+nu))
    lam=young_pa*nu/((1+nu)*(1-2*nu))
    return {'model':'Newton 1.5.1 SolverVBD tetrahedral effective solid',
            'young_modulus_pa_estimate':young_pa,'poisson_ratio_estimate':nu,
            'lame_mu_pa':mu,'lame_lambda_pa':lam,'damping_estimate':75.,
            'surface_triangles':int(len(faces)),'tetrahedra':int(len(tets)),
            'vertices':int(len(points)),
            'volume_model_note':'Gmsh tetrahedral volume with exact Blender visual boundary; all visible appendages deform',
            'stiffness_evidence':'Uncalibrated effective fill approximation; no IKEA compression curve published'}


def decorate_usd(path, p):
    stage=Usd.Stage.Open(str(path))
    if not stage: raise RuntimeError(path)
    root=stage.GetDefaultPrim()
    if not root: raise RuntimeError('Missing USD default prim: '+str(path))
    if p['body_type']=='rigid':
        UsdPhysics.RigidBodyAPI.Apply(root)
        mass=UsdPhysics.MassAPI.Apply(root)
        m=p['mass_kg']; x,y,z=p['nominal_outer_size_m']
        mass.CreateMassAttr(m)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,z/2))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(m*(y*y+z*z)/12,
                                               m*(x*x+z*z)/12,
                                               m*(x*x+y*y)/12))
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
    pm=UsdShade.Material.Define(stage,str(root.GetPath())+'/physics_materials/contact')
    contact=UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    contact.CreateStaticFrictionAttr(p['static_friction_estimate'])
    contact.CreateDynamicFrictionAttr(p['dynamic_friction_estimate'])
    contact.CreateRestitutionAttr(.05 if p['body_type']=='deformable' else .02)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(pm,materialPurpose='physics')
    stage.GetRootLayer().Save()


def main():
    index_path=ROOT/'assets/index.json'
    index=json.loads(index_path.read_text())
    for p in SPECS:
        slug=p['slug']; folder=GROUP.parent/slug
        usd=folder/(slug+'.usdc')
        if not usd.is_file():
            print('PENDING',slug,'Blender export absent')
            continue
        decorate_usd(usd,p)
        physics=dict(p)
        if p['body_type']=='deformable':
            physics.update(tetrahedral_core(folder,p['order_row'],p['mass_kg']))
            physics['restitution_estimate']=.05
        else:
            x,y,z=p['nominal_outer_size_m']; m=p['mass_kg']
            physics.update({'center_of_mass_m':[0,0,z/2],
                            'diagonal_inertia_kg_m2':[m*(y*y+z*z)/12,
                                                      m*(x*x+z*z)/12,
                                                      m*(x*x+y*y)/12],
                            'inertia_evidence':'uniform nominal bounding-box approximation, not measured',
                            'restitution_estimate':.02,
                            'collision_approximation':'per-component convex hull'})
        (folder/'physics').mkdir(exist_ok=True)
        (folder/'physics/material.json').write_text(json.dumps(physics,ensure_ascii=False,indent=2)+'\n')
        prefix=f'assets/objects/project/{slug}/'
        files={'usd':prefix+slug+'.usdc','newton_usd':prefix+slug+'.usdc',
               'glb':prefix+slug+'.glb','texture':prefix+'textures/base_color.png',
               'preview':prefix+'preview.png',
               'ovrtx_preview':prefix+'ovrtx_preview.png',
               'physics':prefix+'physics/material.json',
               'mesh_stats':prefix+'mesh_stats.json',
               'builder':'assets/objects/project/ikea_sunlight_001/build_blender.py',
               'specification':'assets/objects/project/ikea_sunlight_001/specs.json',
               'source_records':'assets/objects/project/ikea_sunlight_001/source_records.json',
               'readme':'assets/objects/project/ikea_sunlight_001/README.md'}
        if p['body_type']=='deformable':
            files['tetrahedral_mesh']=prefix+'physics/deformable_core.npz'
            files['visual_surface']=prefix+'physics/visual_surface.npz'
            if p['order_row'] in (23,24):
                files['head_texture']=prefix+'textures/head_detail.png'
        result_path=ROOT/'datasets/ikea_sunlight_plush_grasps_001'/(slug+'_result.json')
        result=json.loads(result_path.read_text()) if result_path.is_file() else None
        asset={'id':'object:project:'+slug,'type':'object',
               'source':'Project-authored Blender geometry from IKEA product specification and visual reference',
               'source_revision':'ikea_sunlight_001_20261006_refined',
               'license_status':('Project-authored geometry; Claude Monet artwork reproduction is public domain (NGA/Wikimedia Commons)'
                                 if p['order_row']==19 else 'Project-authored geometry and textures; IKEA product images used only as reference'),
               'status':('gpu_two_box_soft_grasp_lift_shake_passed' if result and result.get('passed')
                         else 'authored_visual_and_physics_parameters_grasp_unverified') if p['body_type']=='deformable' else 'authored_rigid_visual_and_collision_load_unverified',
               'files':files,'units':{'length':'metre','mass':'kilogram','up_axis':'Z','origin':'center_xy_lowest_z_zero'},
               'physics':{'body_type':p['body_type'],'mass_kg':p['mass_kg'],
                          'nominal_outer_size_m':p['nominal_outer_size_m'],
                          'static_friction_estimate':p['static_friction_estimate'],
                          'dynamic_friction_estimate':p['dynamic_friction_estimate'],
                          'mass_evidence':p['mass_evidence'],
                          'friction_evidence':p['friction_evidence'],
                          'geometry':'tetrahedral effective solid' if p['body_type']=='deformable' else 'single rigid body, per-mesh convex-hull collision'},
               'appearance_reference_url':p['source_url'],
               'artwork_source_url':'https://commons.wikimedia.org/wiki/File:Claude_Monet,_The_Seine_at_Giverny,_1897,_NGA_46655.jpg' if p['order_row']==19 else None,
               'ikea_article_number':p['article_number'],
               'order_row':p['order_row'],'ordered_quantity':p['ordered_quantity'],
               'limitations':['Nominal dimensions may include documented estimated secondary extents',
                              'Mass is inferred from packaged weight; friction and inertia are engineering estimates',
                              'Triangle budget limits silhouette detail; plush moduli remain uncalibrated estimates']}
        if result and result.get('passed'):
            # Record local evidence outside `files`: datasets are intentionally
            # ignored and a portable asset catalog must still load without it.
            base='datasets/ikea_sunlight_plush_grasps_001/'+slug
            asset['local_validation_evidence']={
                'video':base+'_grasp_success.mp4','summary':base+'_result.json',
                'trace':base+'_trace.json',
                'minimum_lift_during_shake_m':result['minimum_lift_during_shake_m'],
                'maximum_planar_slip_m':result['maximum_planar_slip_m'],
                'mesh_content_sha256':result.get('mesh_content_sha256'),
                'material_parameters_sha256':result.get('material_parameters_sha256')}
        (folder/'asset.json').write_text(json.dumps(asset,ensure_ascii=False,indent=2)+'\n')
        index['assets'][asset['id']]=f'objects/project/{slug}/asset.json'
        print('PHYSICS',slug)
    index_path.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
