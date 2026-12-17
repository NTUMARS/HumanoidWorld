"""Confirm unchanged validated dynamics and the new scan appearance mapping."""
import ast,json,hashlib
import numpy as np
from pathlib import Path
from ekrar_scene import ROOT,NAMES,EkrarScene
from check_fold_contact import check

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    baseline=json.loads((ROOT/'validated_physics_baseline.json').read_text())
    comparison={name:digest(ROOT/name)==expected for name,expected in baseline['files'].items()};assert all(comparison.values())
    def physics_ast(p):
        tree=ast.parse(p.read_text(encoding='utf8'))
        return ast.dump(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ClothesSimulation'))
    assert hashlib.sha256(physics_ast(ROOT/'newton_clothes.py').encode()).hexdigest()==baseline['ClothesSimulation_ast_sha256']
    base=json.loads((ROOT/'ekrar_validation/validation.json').read_text());assert base['combined_validation_pass'] and base['extended_hang_check']['passed']
    checks={};poses=[('startup','ekrar_validation/settled_start.npz',True),('8s','qa/ekrar_8s.npz',True),('16s','qa/fold_hang_16s.npz',True),('floor','qa/fold_drop_5s.npz',False)]
    for label,path,supported in poses:
        s=EkrarScene();data=np.load(ROOT/path);rows={}
        for i,(name,g) in enumerate(zip(NAMES,s.make_garments())):
            v=data['positions'][i*len(g.v):(i+1)*len(g.v)]
            g.fold_binding.contact_pose=data['body_q'][0];g.fold_binding.contact_enabled=supported
            p,cov=g.deform(v);assert np.isfinite(p).all() and np.isfinite(cov).all()
            assert np.linalg.eigvalsh(cov).min()>-1e-10
            core=(g.raw[:,2]>g.raw[:,2].max()-.065)&(g.alpha[:,0]>.02)
            a=g.raw[core,:3].astype(float);b=p[core].astype(float);a-=a.mean(0);b-=b.mean(0)
            u,_,vh=np.linalg.svd(a.T@b);r=vh.T@u.T
            if np.linalg.det(r)<0:vh[-1]*=-1;r=vh.T@u.T
            residual=np.linalg.norm(a@r.T-b,axis=1)
            row=dict(top65mm_rigid_shape_rms_m=float(np.sqrt(np.mean(residual**2))),display_contact_max_m=g.fold_binding.last_contact_max_displacement)
            if supported:assert row['top65mm_rigid_shape_rms_m']<.004
            else:
                g.fold_binding.relative_display=None;old,oldcov=g.deform(v)
                row['floor_max_change_vs_v6_m']=float(np.linalg.norm(p-old,axis=1).max())
                assert row['floor_max_change_vs_v6_m']<1e-6 and np.max(abs(oldcov-cov))<1e-9
            rows[name]=row
        checks[label]=rows
    contacts={label:check(ROOT/path) for label,path in [('8s','qa/ekrar_8s.npz'),('16s','qa/fold_hang_16s.npz')]}
    assert all(c['visible_fold_centers_inside_rod']==0 and c['cloth_intersections_inside_shaft']==0 for pose in contacts.values() for c in pose.values())
    report=dict(physical_files_identical_to_validated_v6=comparison,physics_simulation_class_identical=True,inherited_physics_validation='Original v6 16 s hanging + push and 5 s free drop, unchanged physical files and solver code. This v7 changes appearance binding only.',appearance_checks=checks,contact_checks=contacts,limitation='Gaussian appearance follows relative motion of inferred contact proxy; its visible rest shape differs from the contact mesh. This is not recovered real garment topology.',passed=True)
    (ROOT/'ekrar_validation/straight_display_validation.json').write_text(json.dumps(report,indent=2));print('STRAIGHT_DISPLAY_VALIDATED',json.dumps(checks),flush=True)

if __name__=='__main__':main()
