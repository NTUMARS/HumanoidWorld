"""Source preservation, cage continuity, actual USD loading and elastic response QA."""
from runtime_setup import configure
configure()
from pathlib import Path
import hashlib,json
import numpy as np
from pxr import Usd,UsdUtils
from gaussian_skin import GaussianSkin
from cloth_lining import ClothLining
from newton_deformable import DeformableHamper
ROOT=Path(__file__).resolve().parent

def run():
    asset=ROOT/'BeigeHamper_Deformable.usd';skin=GaussianSkin(asset)
    expected='ded63554b9bf749e465145c55be0ca6740c183e28b9481646c4d9ce9687935a9'
    actual=hashlib.sha256(skin.raw[:40200].tobytes()).hexdigest();assert actual==expected
    _,assets,missing=UsdUtils.ComputeAllDependencies(str(asset));assert not assets and not missing
    lining=ClothLining(skin);lp,lc=lining.deform(skin.v)
    stage=Usd.Stage.Open(str(asset));authored=np.array(stage.GetPrimAtPath('/Hamper/ClothOpacityLining').GetAttribute('positions').Get())
    assert np.array_equal(lp,authored)
    edges=np.sort(skin.f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    unique,counts=np.unique(edges,axis=0,return_counts=True)
    boundary=unique[counts==1];assert (counts<=2).all() and len(boundary)==64
    assert np.all(skin.v[boundary,2]>.58), 'Only the open top may have a boundary'
    filled=np.load(ROOT/'deformable_filled_state.npz')['vertices'][:len(skin.v)]
    empty=np.load(ROOT/'deformable_empty_state.npz')['vertices'][:len(skin.v)]
    p,cov=skin.deform(filled);assert np.isfinite(p).all() and np.isfinite(cov).all()
    assert np.linalg.eigvalsh(cov).min()>0
    lp,lc=lining.deform(filled);assert np.isfinite(lp).all() and np.linalg.eigvalsh(lc).min()>0
    assert np.array_equal(p[skin.rigid],skin.p[skin.rigid].astype(np.float32))
    mid=(skin.v[:,2]>.06)&(skin.v[:,2]<.40)
    bulge=np.linalg.norm(filled[:,:2],axis=1)-np.linalg.norm(empty[:,:2],axis=1)
    sim=DeformableHamper(filled=True,asset_path=asset);sim.enable_filling(False)
    sim.step(60);baseline=sim.metrics();sim.press_rim();pressed=[]
    for _ in range(24):sim.step();pressed.append(sim.metrics()['rim_max_displacement_m'])
    sim.step(90);recovered=sim.metrics();sim.reset()
    reset_error=float(np.max(np.abs(sim.a.particle_q.numpy()-sim.initial_q)))
    assert reset_error<1e-7
    assert max(pressed)>baseline['rim_max_displacement_m']*1.5
    assert recovered['rim_max_displacement_m']<max(pressed)*.5
    assert recovered['finite'] and recovered['pin_max_error_m']==0
    report={'source_count':40200,'source_raw_sha256':actual,'raw_records_bitwise_preserved':True,
      'bottom_completion_count':skin.bottom_count,'feet_completion_count':skin.feet_count,
      'hidden_source_display_points':int((skin.alpha[:40200]==0).sum()),
      'inferred_opaque_lining_points':len(lp),'lining_usd_and_runtime_match':True,
      'usd_standalone':True,'cage_vertices':len(skin.v),'cage_triangles':len(skin.f),
      'open_top_boundary_edges':len(boundary),'internal_seams_or_nonmanifold_edges':0,
      'rigid_scan_points_unchanged_under_filling':True,'deformed_covariances_positive':True,
      'loaded_minus_empty_outward_p95_m':float(np.quantile(bulge[mid],.95)),
      'loaded_minus_empty_outward_max_m':float(bulge[mid].max()),
      'press_force_n':6,'press_duration_s':.35,'rim_baseline_displacement_m':baseline['rim_max_displacement_m'],
      'rim_peak_pressed_displacement_m':max(pressed),'rim_recovered_displacement_m':recovered['rim_max_displacement_m'],
      'reset_max_error_m':reset_error,'frame_fixture':'World-fixed filling test; not free carrying',
      'material_calibrated':False,'rim_model':'VBD stiff band plus compliant XPBD rest-shape supports'}
    (ROOT/'deformable_validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':run()
