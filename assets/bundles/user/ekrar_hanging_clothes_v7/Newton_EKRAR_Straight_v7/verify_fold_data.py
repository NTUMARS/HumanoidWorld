"""Source fidelity and composed USD pose checks independent of simulation stepping."""
import os
os.environ['PXR_WORK_THREAD_LIMIT']='1'
import json,hashlib
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom
from ekrar_scene import EkrarScene,ROOT,NAMES,ASSET

def main():
    scene=EkrarScene();gs=scene.make_garments();stage=Usd.Stage.Open((ROOT/'EKRAR_Hanging_Clothes.usd').as_posix())
    pose=np.load(ROOT/'ekrar_validation/settled_start.npz');rows={}
    for i,(name,g) in enumerate(zip(NAMES,gs)):
        meta=json.loads((ROOT/name/'manifest.json').read_text());source=(ROOT/name/'original_gaussians.ply').read_bytes()
        body=source.split(b'end_header\n',1)[1]
        assert body==g.raw.tobytes()
        assert hashlib.sha256(body).hexdigest()==meta['raw_records_sha256']
        original=Usd.Stage.Open((ROOT/name/(name+'.usd')).as_posix())
        gp=original.GetPrimAtPath('/Garment/ScanFrame/Gaussians')
        assert np.array_equal(np.asarray(gp.GetAttribute('positions').Get()),g.raw[:,:3])
        assert not original.GetPrimAtPath('/Garment/InferredFabricArch')
        assert len(g.v)==1272 and len(g.f)==2496 and len(g.arch_faces)==0
        mesh=trimesh.Trimesh(g.v,g.f,process=False)
        assert len(mesh.split(only_watertight=False))==1
        g.fold_binding.contact_pose=pose['body_q'][0]
        p,cov=g.deform(pose['positions'][i*len(g.v):(i+1)*len(g.v)])
        composed=stage.GetPrimAtPath('/World/'+name+'/ScanFrame/Gaussians')
        transform=np.asarray(UsdGeom.Xformable(composed).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        xyz=np.asarray(composed.GetAttribute('positions').Get())
        world=np.column_stack([xyz,np.ones(len(xyz))])@transform
        error=float(np.linalg.norm(world[:,:3]-p,axis=1).max());assert error<2e-6
        scales=np.asarray(composed.GetAttribute('scales').Get())
        orientations=composed.GetAttribute('orientations').Get()
        quats=np.array([[*q.GetImaginary(),q.GetReal()] for q in orientations])
        axes=Rotation.from_quat(quats).as_matrix()*scales[:,None,:]
        world_axes=g.rotation@axes
        restored_cov=world_axes@world_axes.transpose(0,2,1)
        cov_error=float(abs(restored_cov-cov).max());assert cov_error<1e-7
        upper=g.fold_binding.weight>.9999
        before=np.linalg.eigvalsh(g.cov0[upper]);after=np.linalg.eigvalsh(cov[upper])
        eigen_error=float(np.max(np.abs(after-before)/np.maximum(before,1e-10)))
        assert eigen_error<.01,'Upper fold ellipsoids must not be flattened into a thin collar'
        assert np.array_equal(np.asarray(composed.GetAttribute('source:rawFloat32Records').Get()),g.raw.ravel())
        assert not stage.GetPrimAtPath('/World/'+name+'/InferredCollarSurface')
        assert np.array_equal(np.asarray(composed.GetAttribute('opacities').Get()),g.alpha[:,0])
        cleanup=json.loads((ROOT/'appearance_cleanup.json').read_text())[name]
        assert int((g.alpha[:,0]==0).sum())==cleanup['hidden_display_strays']
        rows[name]=dict(source_points=len(g.raw),source_records_byte_identical=True,original_positions_unchanged=True,
                       synthetic_points=0,added_strap_faces=0,connected_components=1,usd_preview_max_error_m=error,
                       usd_covariance_max_error_m2=cov_error,source_sha256=meta['raw_records_sha256'],
                       inferred_visible_collar_faces=0,display_strays_hidden=cleanup['hidden_display_strays'],
                       display_needle_axes_shortened=len(cleanup['shortened_needle_indices']),
                       upper_ellipsoid_eigenvalue_max_relative_error=eigen_error)
    assert hashlib.sha256(ASSET.read_bytes()).hexdigest()=='5e2a38ea994fbc65ae1a1cf2187f1340bf4e44170eb55186701f3edf807447cb'
    path=ROOT/'ekrar_validation/data_fidelity.json';path.write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
