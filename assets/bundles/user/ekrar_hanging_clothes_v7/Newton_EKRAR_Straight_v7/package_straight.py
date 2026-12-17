"""Package the verified original-scan appearance revision with unchanged v6 physics."""
import os
os.environ['PXR_WORK_THREAD_LIMIT']='1'
from pathlib import Path
import json,hashlib,zipfile
from pxr import Usd,Sdf
ROOT=Path(__file__).resolve().parent

def main():
    report=json.loads((ROOT/'ekrar_validation/validation.json').read_text())
    assert report['combined_validation_pass'] and report['fold_contact_pass']
    assert all(v['pass'] for v in report['free_drop_checks'].values())
    assert report['extended_hang_check']['passed']
    straight=json.loads((ROOT/'ekrar_validation/straight_display_validation.json').read_text())
    assert straight['passed']
    fidelity=json.loads((ROOT/'ekrar_validation/data_fidelity.json').read_text())
    assert all(v['source_records_byte_identical'] and v['inferred_visible_collar_faces']==0 for v in fidelity.values())
    paths=['README.txt','README_original_scan_straight_hang.txt','open_ekrar_hanging_check.ps1','run_ekrar.py','run_newton.py','newton_clothes.py',
           'ekrar_scene.py','collar_binding.py','fold_binding.py','prepare_fold.py','validate_fold.py','check_ekrar_surface.py','check_fold_contact.py','package_straight.py',
           'render_fold_scene.py','rasterize.py','inspect_scans.py','qa/offline_render_provenance.json',
           'check_long_fold.py','complete_fold_validation.py','qa/fold_hang_16s.npz',
           'requirements.txt','physics_config.json','manifest.json','top_reconstruction_report.json','appearance_cleanup.json','verify_fold_data.py',
           'EKRAR_Hanging_Clothes.usd','ekrar_validation/settled_start.npz','ekrar_validation/fold_preparation_seed.npz','ekrar_validation/relaxation.json',
           'ekrar_validation/placements.json','ekrar_validation/validation.json','ekrar_validation/data_fidelity.json',
           'qa/ekrar_8s.npz','qa/fold_drop_5s.npz','qa/fold_overview.png','qa/fold_black.png','qa/fold_black_rear.png','qa/fold_green.png','qa/fold_green_rear.png','qa/fold_floor.png']
    paths += ['relative_scan_binding.py','straight_display.json','straight_display_reference.npz','prepare_straight_display.py','export_straight_display.py','verify_straight_display.py','validated_physics_baseline.json','ekrar_validation/straight_display_validation.json']
    files=[ROOT/p for p in paths]
    for name in ['BlackLinen','GreenLinen']:files.extend(p for p in (ROOT/name).iterdir() if p.is_file())
    files.extend(p for p in (ROOT/'ekrar_validation/ekrar_coat_stand_newton').rglob('*') if p.is_file())
    files=sorted(set(files));stage=Usd.Stage.Open((ROOT/'EKRAR_Hanging_Clothes.usd').as_posix())
    assert len([p for p in stage.Traverse() if p.GetTypeName()=='ParticleField3DGaussianSplat'])==2
    assert not any('InferredCollarSurface' in str(p.GetPath()) or 'InferredFabricArch' in str(p.GetPath()) for p in stage.Traverse())
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
                value=attr.Get()
                if value and value.path:assert value.resolvedPath,(prim.GetPath(),value)
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    mf=ROOT/'straight_package_sha256.json';mf.write_text(json.dumps(manifest,indent=2),encoding='utf8');files.append(mf)
    output=ROOT/'Newton_EKRAR_OriginalScan_StraightHang_v7.zip';prefix='Newton_EKRAR_Straight_v7/'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,prefix+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for name,digest in manifest.items():assert hashlib.sha256(z.read(prefix+name)).hexdigest()==digest
    print('V7_PACKAGE_VERIFIED',str(output),output.stat().st_size,len(files),'files',flush=True)

if __name__=='__main__':main()
