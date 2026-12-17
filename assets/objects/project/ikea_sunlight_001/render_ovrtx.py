"""Render the authored USD assets with the installed OVRTX backend.

Uses one renderer and moves a camera between the 29 SKU displays, so each
`ovrtx_preview.png` is an actual OVRTX frame of the Blender-exported USD.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

GROUP=Path(__file__).resolve().parent
ROOT=GROUP.parents[3]
PRODUCTS=json.loads((GROUP/'specs.json').read_text())['products']


def camera_matrix(center, span, h):
    x,y=center
    target=Gf.Vec3d(x,y,h*.47)
    eye=Gf.Vec3d(x+span*.90,y-span*1.28,h*.47+span*.82)
    return Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse()


def make_stage(width,height):
    from isaaclab_ov.renderers.ovrtx_usd import (
        build_render_product_as_string,create_scene_partition_attributes,
        export_stage_to_string)
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.Xform.Define(stage,'/World')
    UsdGeom.Xform.Define(stage,'/World/envs')
    root=UsdGeom.Xform.Define(stage,'/World/envs/env_0')
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    for i,p in enumerate(PRODUCTS):
        x=(i%5)*4.; y=(i//5)*4.
        path=GROUP.parent/p['slug']/(p['slug']+'.usdc')
        prim=UsdGeom.Xform.Define(stage,f'/World/envs/env_0/{p["slug"]}')
        prim.AddTranslateOp().Set(Gf.Vec3d(x,y,0))
        prim.GetPrim().GetReferences().AddReference(str(path.resolve()))
        floor=UsdGeom.Cube.Define(stage,f'/World/envs/env_0/floor_{i}')
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set(Gf.Vec3d(x,y,-.035))
        floor.AddScaleOp().Set(Gf.Vec3f(3.0,3.0,.07))
        floor.CreateDisplayColorAttr([Gf.Vec3f(.65,.66,.67)])
    camera_path='/World/envs/env_0/camera'
    camera=UsdGeom.Camera.Define(stage,camera_path)
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(20.955*height/width)
    camera.CreateFocalLengthAttr(18.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01,1000.))
    camera.AddTransformOp().Set(camera_matrix((0,0),1.,1.))
    dome=UsdLux.DomeLight.Define(stage,'/World/envs/env_0/ambient')
    dome.CreateIntensityAttr(450.)
    key=UsdLux.SphereLight.Define(stage,'/World/envs/env_0/key_light')
    key.CreateIntensityAttr(50000.)
    key.CreateRadiusAttr(1.5)
    key.AddTranslateOp().Set(Gf.Vec3d(8,-5,11))
    create_scene_partition_attributes(stage,1)
    source=export_stage_to_string(stage,1,source_paths=(),keep_env_roots=True)
    snippet,product=build_render_product_as_string(
        width=width,height=height,num_envs=1,data_types=['rgb'],
        camera_rel_path='camera',device_id=0,enable_shadows=True)
    source+='\n'+snippet
    authored=Usd.Stage.CreateInMemory()
    if not authored.GetRootLayer().ImportFromString(source):
        raise RuntimeError('Cannot compose OVRTX stage')
    authored.GetPrimAtPath(product).CreateAttribute(
        'omni:rtx:rtpt:spp',Sdf.ValueTypeNames.Int).Set(4)
    return authored.GetRootLayer().ExportToString(),product,camera_path


def main():
    from humanoid_newton.rendering.render_vars import render_var
    from ovrtx import Device,PrimMode,Renderer,RendererConfig,Semantic,TextureStreamingMode
    import warp as wp
    a=argparse.ArgumentParser()
    a.add_argument('--slug',default=None)
    a.add_argument('--width',type=int,default=640)
    args=a.parse_args()
    products=[p for p in PRODUCTS if args.slug is None or p['slug']==args.slug]
    if not products: raise ValueError(args.slug)
    source,product,camera_path=make_stage(args.width,args.width)
    log=ROOT/'debug/outputs/ikea_sunlight_order_20261005/ovrtx_render.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    renderer=Renderer(RendererConfig(log_level='warning',log_file_path=str(log),
        read_gpu_transforms=False,keep_system_alive=True,
        suppress_deprecation_warnings=True,
        texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS))
    binding=None
    try:
        renderer.open_usd_from_string(source)
        asset_paths=[f'/World/envs/env_0/{p["slug"]}' for p in PRODUCTS]
        floor_paths=[f'/World/envs/env_0/floor_{i}' for i in range(len(PRODUCTS))]
        renderer.write_attribute([camera_path],'omni:resetXformStack',
                                 np.ones(1,dtype=np.bool_))
        binding=renderer.bind_attribute([camera_path],'omni:xform',
                semantic=Semantic.XFORM_MAT4x4,prim_mode=PrimMode.EXISTING_ONLY)
        if binding is None: raise RuntimeError('Camera binding failed')
        thumbs=[]
        for p in products:
            i=PRODUCTS.index(p); x=(i%5)*4.;y=(i//5)*4.
            visibility=['inherited' if j==i else 'invisible' for j in range(len(PRODUCTS))]
            renderer.write_attribute(asset_paths,'visibility',visibility)
            renderer.write_attribute(floor_paths,'visibility',visibility)
            w,d,h=p['nominal_outer_size_m'];span=max(w,d,h)
            cam=np.asarray(camera_matrix((x,y),span,h),dtype=np.float64)
            binding.write(cam[None,:,:].copy())
            for _ in range(2):
                batch=renderer.step(render_products={product},delta_time=1/15)
            frame=batch[product].frames[0]
            with render_var(frame, 'LdrColor').map(device=Device.CUDA,sync_stream=0) as mapped:
                mapped.wait()
                px=wp.from_dlpack(mapped).numpy()
                if px.dtype==np.uint32: px=px.view(np.uint8).reshape(*px.shape,4)
                rgb=px[:,:,:3].copy()
            if rgb.shape!=(args.width,args.width,3) or rgb.std()<2:
                raise RuntimeError(f'{p["slug"]}: empty OVRTX image, {rgb.shape}, std {rgb.std()}')
            out=GROUP.parent/p['slug']/'ovrtx_preview.png'
            Image.fromarray(rgb).save(out)
            thumbs.append((p,Image.fromarray(rgb).resize((224,224))))
            print('OVRTX',p['slug'],out,'RGB',round(float(rgb.mean()),1),flush=True)
            del frame,batch
        if args.slug is None:
            sheet=Image.new('RGB',(5*244,6*260),'#dddddd')
            draw=ImageDraw.Draw(sheet)
            for i,(p,im) in enumerate(thumbs):
                x=(i%5)*244+10;y=(i//5)*260
                sheet.paste(im,(x,y))
                draw.text((x,y+228),f'{p["order_row"]:02d} {p["slug"][:23]}',fill='#202020')
            sheet.save(GROUP/'ovrtx_preview_sheet.jpg',quality=90)
    finally:
        if binding is not None: binding.unbind()
        renderer.destroy()


if __name__=='__main__': main()
