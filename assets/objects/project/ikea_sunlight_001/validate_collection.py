"""Check catalog structure, textures, mesh caps and USD physics for 29 SKUs."""
import json
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

GROUP=Path(__file__).resolve().parent
ROOT=GROUP.parents[3]
P=json.loads((GROUP/'specs.json').read_text())['products']
INDEX=json.loads((ROOT/'assets/index.json').read_text())['assets']
assert len(P)==29 and len({p['article_number'] for p in P})==29
counts=[]
for p in P:
    slug=p['slug']; folder=GROUP.parent/slug; asset_id='object:project:'+slug
    assert INDEX[asset_id]==f'objects/project/{slug}/asset.json'
    manifest=json.loads((folder/'asset.json').read_text())
    assert manifest['id']==asset_id
    for value in manifest['files'].values():
        assert (ROOT/value).is_file(),value
    glb=trimesh.load(folder/(slug+'.glb'),force='scene')
    faces=sum(len(g.faces) for g in glb.geometry.values())
    stats=json.loads((folder/'mesh_stats.json').read_text())
    # glTF removes coincident backfaces from two-sided leaf meshes.
    assert 0<faces<=stats['triangles']<=500,(slug,faces,stats)
    stage=Usd.Stage.Open(str(folder/(slug+'.usdc')))
    root=stage.GetDefaultPrim()
    assert root and stage.GetMetadata('upAxis')=='Z',slug
    textured=False
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            for inp in UsdShade.Shader(prim).GetInputs():
                if 'file' in inp.GetBaseName().lower():
                    path=inp.Get()
                    if path:
                        assert (folder/str(path).strip('@')).resolve().is_file(),(slug,path)
                        textured=True
    assert textured,slug
    rigid=UsdPhysics.RigidBodyAPI(root)
    if p['body_type']=='rigid':
        assert rigid and rigid.GetPrim().HasAPI(UsdPhysics.RigidBodyAPI),slug
        assert sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse())>0,slug
    else:
        assert not root.HasAPI(UsdPhysics.RigidBodyAPI),slug
        mesh=np.load(folder/'physics/deformable_core.npz')
        xyz=mesh['points_m'];tet=mesh['tets'];surf=mesh['surface_triangles']
        assert 0<len(xyz)<=500 and 0<len(tet)<=500 and 0<len(surf)<=500,slug
        visual=np.load(folder/'physics/visual_surface.npz')
        assert np.array_equal(xyz[:int(mesh['surface_vertex_count'])],visual['points_m']),slug
        assert np.array_equal(surf,visual['faces']),slug
        assert np.array_equal(mesh['surface_material_ids'],visual['material_ids']),slug
        usd_meshes=[UsdGeom.Mesh(pr) for pr in stage.Traverse() if pr.IsA(UsdGeom.Mesh)]
        assert len(usd_meshes)==1,slug
        usd_points=np.asarray(usd_meshes[0].GetPointsAttr().Get(),dtype='f')
        usd_faces=np.asarray(usd_meshes[0].GetFaceVertexIndicesAttr().Get(),dtype=np.int32).reshape(-1,3)
        assert np.array_equal(usd_points,visual['points_m']) and np.array_equal(usd_faces,surf),slug
        pts=xyz[tet]
        vol=np.abs(np.einsum('ij,ij->i',np.cross(pts[:,1]-pts[:,0],
                        pts[:,2]-pts[:,0]),pts[:,3]-pts[:,0]))/6
        assert np.isfinite(xyz).all() and np.min(vol)>1e-12,slug
        result_path=ROOT/'datasets/ikea_sunlight_plush_grasps_001'/(slug+'_result.json')
        if result_path.is_file():
            result=json.loads(result_path.read_text())
            q=np.asarray(xyz,dtype='f')
            if p['order_row']==24:
                q=q[:,[1,0,2]]*np.array([1.,-1.,1.],dtype='f')
            q[:,2]+=.762
            fingerprint=hashlib.sha256(q.tobytes()+tet.tobytes()+surf.tobytes()).hexdigest()
            assert fingerprint==result.get('mesh_content_sha256'),slug
            mat=json.loads((folder/'physics/material.json').read_text())
            physical=hashlib.sha256(json.dumps({k:mat[k] for k in
                ('mass_kg','lame_mu_pa','lame_lambda_pa','damping_estimate')},
                sort_keys=True).encode()).hexdigest()
            assert physical==result.get('material_parameters_sha256'),slug
    counts.append((slug,faces))
print(json.dumps({'count':len(counts),'visual_triangle_range':[min(n for _,n in counts),
                  max(n for _,n in counts)],'flexible_count':sum(p['body_type']=='deformable' for p in P),
                  'rigid_count':sum(p['body_type']=='rigid' for p in P),
                  'status':'pass'},indent=2))
