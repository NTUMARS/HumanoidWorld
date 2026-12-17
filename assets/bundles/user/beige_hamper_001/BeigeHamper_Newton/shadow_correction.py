"""Reversible display-only cleanup of low dark scan remnants; no point deletion."""
from runtime_setup import configure
configure()
from pathlib import Path
import json, hashlib
import numpy as np
from pxr import Usd, Vt, Sdf
from inspect_scan import read_ply

ROOT=Path(__file__).resolve().parent

def apply_correction():
    _,_,raw=read_ply(ROOT/'hamper_original.ply')
    selection=json.loads((ROOT/'selection.json').read_text())
    p=(raw[:,:3]-np.array(selection['origin_source']))@np.array(selection['local_to_source_rotation'])
    rgb=np.clip(.5+.28209479177387814*raw[:,6:9],0,1)
    mask=(p[:,2]<.055)&(rgb.mean(1)<.36)&((rgb[:,0]-rgb[:,2])<.08)
    original=1/(1+np.exp(-raw[:,9]));clean=original.copy();clean[mask]=0
    stage=Usd.Stage.Open(str(ROOT/'BeigeHamper.usd'))
    g=stage.GetPrimAtPath('/Hamper/ScanFrame/Gaussians')
    opacity=g.GetAttribute('opacities')
    opacity.Clear()  # A local value would be stronger than the variant opinions.
    variants=g.GetVariantSets().AddVariantSet('scanAppearance')
    for name,value in [('original',original),('cleanBottom',clean)]:
        variants.AddVariant(name);variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            g.CreateAttribute('opacities',Sdf.ValueTypeNames.FloatArray).Set(Vt.FloatArray.FromNumpy(value))
    variants.SetVariantSelection('cleanBottom')
    g.CreateAttribute('displayCorrection:maskedLocalIndices',Sdf.ValueTypeNames.IntArray,custom=True).Set(Vt.IntArray.FromNumpy(np.flatnonzero(mask).astype(np.int32)))
    g.SetCustomDataByKey('bottomShadowCorrection','Reversible opacity mask only. All source records and all positions retained. Choose scanAppearance=original to restore.')
    stage.GetRootLayer().Save()
    original_layer=Usd.Stage.CreateNew(str(ROOT/'BeigeHamper_Original.usda'))
    original_layer.GetRootLayer().subLayerPaths=['BeigeHamper.usd']
    original_layer.OverridePrim('/Hamper/ScanFrame/Gaussians').GetVariantSets().GetVariantSet('scanAppearance').SetVariantSelection('original')
    original_layer.GetRootLayer().Save()
    np.save(ROOT/'shadow_display_mask.npy',mask)
    report={
        'method':'Display-only zero-opacity mask on low dark neutral/blue splats; conservative heuristic reviewed from front and back.',
        'rule':{'local_z_below_m':.055,'mean_rgb_below':.36,'red_minus_blue_below':.08},
        'total_point_records':len(raw),'display_masked_points':int(mask.sum()),
        'remaining_nonzero_opacity_points':int((clean>0).sum()),
        'deleted_point_records':0,'modified_source_float32_values':0,
        'raw_record_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),
        'physics_changed':False,'default_variant':'cleanBottom','restore_variant':'original',
        'note':'The scan contains baked illumination. This removes a visible bottom remnant; it is not intrinsic albedo recovery or a new physically simulated shadow.'}
    (ROOT/'shadow_correction.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

if __name__=='__main__':print(json.dumps(apply_correction(),indent=2))
