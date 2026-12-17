"""Publish authored MJCF visual meshes as USD, without a second physics model.

MuJoCo compilation resolves mesh frames, defaults and material colors. Newton
still imports and steps all physics, including the authored finger equalities.
"""
from pathlib import Path

ANODIZED_MDL = Path(__file__).resolve().parents[3] / 'assets/materials/nvidia_vmaterials/aluminum_anodized/Aluminum_Anodized.mdl'
# MDL finishes and inputs from Unitree's g1_43dof_s3.usda (22 silver shells, 28 dark parts).
G1_MDL_FINISHES = {
    # anodization_bump_size .01 = the fine bead-blasted grain of the real shells (.1/.05 read as cm-size mottling)
    True: ('Aluminum_Anodized_Silver', {'anodization_bump_size': .01, 'anodization_roughness': .8,
                                        'color_1': (.5747, .5747, .5747), 'enable_anodization_bump': True,
                                        'factor': .75, 'scratches': 0.}),
    False: ('Aluminum_Anodized', {'anodization_bump_size': .01, 'anodization_roughness': .3,
                                  'color_1': (.105, .1055, .1057), 'factor': .75, 'scratches_bump_strength': .2}),
}


def attach_mjcf_visuals(stage, root_path, source):
    """Create flat body bindings and group-1 meshes for the delivered G1 models."""
    import mujoco
    import numpy as np
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    for body in range(1, source.nbody):
        path = f'{root_path}/{source.body(body).name}'
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
    for geom in range(source.ngeom):
        if source.geom_group[geom] != 1:
            continue  # G1 group 0 contains duplicate collision geometry.
        if source.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('The G1 visual profile requires mesh-only visual group 1')
        if source.mesh(int(source.geom_dataid[geom])).name == 'logo_link':
            continue  # No Unitree logo in renders (display only; physics keeps the geom).
        body = source.body(int(source.geom_bodyid[geom])).name
        path = f'{root_path}/{body}/visual_{geom}'
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh_id = int(source.geom_dataid[geom])
        start, count = int(source.mesh_vertadr[mesh_id]), int(source.mesh_vertnum[mesh_id])
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(source.mesh_vert[start:start+count], dtype=np.float32)))
        start, count = int(source.mesh_faceadr[mesh_id]), int(source.mesh_facenum[mesh_id])
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(source.mesh_face[start:start+count].ravel()))
        mesh.CreateFaceVertexCountsAttr([3] * count)
        # MuJoCo's per-corner normals keep STL creases but smooth curved shells.
        corners = source.mesh_facenormal[start:start+count].ravel() + int(source.mesh_normaladr[mesh_id])
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(source.mesh_normal[corners], dtype=np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        quat = source.geom_quat[geom]
        transform = Gf.Matrix4d().SetRotate(Gf.Quatd(float(quat[0]), Gf.Vec3d(*quat[1:])))
        transform.SetTranslateOnly(Gf.Vec3d(*source.geom_pos[geom]))
        mesh.AddTransformOp().Set(transform)
        material_id = int(source.geom_matid[geom])
        color = source.mat_rgba[material_id] if material_id >= 0 else source.geom_rgba[geom]
        material = UsdShade.Material.Define(stage, path + '/material')
        shader = UsdShade.Shader.Define(stage, path + '/material/surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color[:3])))
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(float(color[3]))
        # The MJCF only distinguishes light shells from dark covers; give each the
        # finish of the real robot (satin anodized aluminium vs. satin black plastic).
        # Base colours are unchanged, so colour-only renderers (Newton warp) are unaffected.
        light = float(np.mean(color[:3])) >= .5
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(.35 if light else 0.)
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.32 if light else .42)
        shader.CreateInput('clearcoat', Sdf.ValueTypeNames.Float).Set(0. if light else .3)
        shader.CreateInput('clearcoatRoughness', Sdf.ValueTypeNames.Float).Set(.2)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        # RTX renderers (OVRTX) prefer the mdl output; others keep the preview surface above.
        subidentifier, inputs = G1_MDL_FINISHES[light]
        mdl = UsdShade.Shader.Define(stage, path + '/material/mdl')
        mdl.SetSourceAsset(Sdf.AssetPath(str(ANODIZED_MDL)), 'mdl')
        mdl.SetSourceAssetSubIdentifier(subidentifier, 'mdl')
        for name, value in inputs.items():
            kind = (Sdf.ValueTypeNames.Bool if isinstance(value, bool) else
                    Sdf.ValueTypeNames.Color3f if isinstance(value, tuple) else Sdf.ValueTypeNames.Float)
            mdl.CreateInput(name, kind).Set(Gf.Vec3f(*value) if isinstance(value, tuple) else value)
        material.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    # Part-level black parts, motor discs and the official Inspire hand visuals (display only).
    from humanoid_newton.rendering.g1_finish import apply_g1_finish
    apply_g1_finish(stage, root_path, source)
    # Registered D455 head and chest cameras with their black CAD brackets (display only).
    if mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_BODY, 'torso_link') >= 0:
        from humanoid_newton.rendering.camera_mounts import attach_camera_mounts
        attach_camera_mounts(stage, root_path)
