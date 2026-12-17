"""Create a portable, source-scene-free delivery folder and ZIP."""
from runtime_setup import configure
configure()
from pathlib import Path
import hashlib, json, shutil, zipfile
import numpy as np
from pxr import Usd, UsdUtils

ROOT=Path(__file__).resolve().parent
DEST=ROOT.parent/'dist'/'BeigeHamper_Newton'
DEST.mkdir(parents=True,exist_ok=True)
manifest=json.loads((ROOT/'manifest.json').read_text())
manifest['display_correction']=json.loads((ROOT/'shadow_correction.json').read_text())
manifest['bottom_completion']=json.loads((ROOT/'bottom_repair.json').read_text())
manifest['feet_completion']=json.loads((ROOT/'feet_repair.json').read_text())
manifest['deformable_physics']=json.loads((ROOT/'deformable_config.json').read_text(encoding='utf-8-sig'))
manifest['deformable_validation']=json.loads((ROOT/'deformable_validation.json').read_text())
manifest['appearance_validation']=json.loads((ROOT/'appearance_validation.json').read_text())
manifest['contents_containment']=json.loads((ROOT/'containment_diagnostic.json').read_text())
manifest['bag_settling_validation']=json.loads((ROOT/'bag_settling_validation.json').read_text())
manifest['default_asset']='BeigeHamper_Deformable.usd'
manifest['active_appearance']='Original scan skin, separate bottom/feet reconstruction and inferred opaque interior coverage'
manifest['limitations']=['Physical properties and scan scale are not measured.',
    'Bottom, feet and interior opacity lining are reconstructed, separate from 40200 original records.',
    'Supports are world-fixed for filling tests. Free carrying with bidirectional rigid/deformable attachments is not implemented.',
    'Reinforced rim uses compliant XPBD rest-shape support; stiffness is approximate.',
    'Use the supplied Newton loader for zone stiffness, attachments and Gaussian deformation.',
    'Uncaptured texture and higher-order SH detail cannot be recovered.']
(ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
files=['BeigeHamper.usd','BeigeHamper_Original.usda','hamper_original.ply',
       'selected_source_indices.npy','excluded_nearby_indices.npy','selection.json',
       'physics_config.json','manifest.json','collision_fit.json','collision_proxy.ply',
       'validation.json','README.txt','requirements.txt','open_newton.ps1',
       'build_asset.py','inspect_scan.py','runtime_setup.py','newton_hamper.py',
       'run_newton.py','validate_asset.py','shadow_correction.py','shadow_correction.json',
       'shadow_display_mask.npy','render_cpu.py','inspect_shadow.py',
       'repair_bottom.py','repair_display_mask.npy','bottom_completion_points.npy',
       'bottom_color_donor_indices.npy','bottom_repair.json','repair_validation.json']
files+=['BeigeHamper_Deformable.usd','build_deformable_usd.py','newton_deformable.py','run_deformable.py',
       'deformable_geometry.py','deformable_config.json','gaussian_skin.py','cloth_lining.py','cloth_backing.py',
       'deformable_cage.npz','deformable_cage.ply','validate_deformable.py','deformable_validation.json',
       'deformable_empty_state.npz','deformable_filled_state.npz','deformable_empty_test.json','deformable_filled_test.json',
       'repair_feet.py','feet_completion_points.npy','feet_display_mask.npy','feet_repair.json','render_deformable.py',
       'package_asset.py']
files+=['validate_appearance.py','appearance_validation.json','inspect_containment.py','containment_diagnostic.json']
files+=['bag_settling_validation.json']
files+=['qa/'+n for n in ['hamper_front.png','hamper_back.png','newton_view.png',
    'newton_browser.png','shadow_before_front.png','shadow_before_back.png',
    'shadow_after_front.png','shadow_after_back.png']]
files+=['qa/'+n for n in ['back_before.png','bottom_before.png','bottom_flat_before.png',
    'back_after.png','front_after.png','bottom_after.png','bottom_flat_after.png',
    'newton_back_repaired.png','newton_bottom_repaired.png']]
files += ['qa/'+p.name for p in (ROOT/'qa').glob('final_*.png')]
for name in files:
    target=DEST/name;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/name,target)
layers,assets,missing=UsdUtils.ComputeAllDependencies(str(DEST/'BeigeHamper.usd'))
assert len(layers)==1 and not assets and not missing
layers,assets,missing=UsdUtils.ComputeAllDependencies(str(DEST/'BeigeHamper_Deformable.usd'))
assert len(layers)==1 and not assets and not missing
stage=Usd.Stage.Open(str(DEST/'BeigeHamper_Original.usda'))
g=stage.GetPrimAtPath('/Hamper/ScanFrame/Gaussians')
assert g.GetVariantSets().GetVariantSet('scanAppearance').GetVariantSelection()=='original'
assert len(g.GetAttribute('positions').Get())==40200
assert int((np.array(g.GetAttribute('opacities').Get())>0).sum())==40200
assert not stage.GetPrimAtPath('/Hamper/ScanFrame/BottomCompletion')
assert not stage.GetPrimAtPath('/Hamper/ScanFrame/FeetCompletion')
checksums={n:hashlib.sha256((DEST/n).read_bytes()).hexdigest() for n in files}
(DEST/'checksums.json').write_text(json.dumps(checksums,indent=2,ensure_ascii=False),encoding='utf8')
archive=DEST.parent/'BeigeHamper_Newton.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name in sorted(files+['checksums.json']):
        file=DEST/name;z.write(file,file.relative_to(DEST.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'folder':str(DEST),'archive':str(archive),'zip_bytes':archive.stat().st_size,
    'files':len(checksums)+1,'standalone_usd_dependencies_verified':True,
    'original_appearance_restore_verified':True},ensure_ascii=False,indent=2))
